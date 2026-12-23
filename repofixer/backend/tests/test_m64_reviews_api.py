"""Focused API and persistence integration tests for M6.4 execution, approval, and publication routes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.agents.models import (
    CandidatePatch,
    FixPlan,
    IssueAnalysis,
    IssueInput,
    PatchValidation,
    PlannedChange,
    WorkflowResult,
)
from app.agents.publication_workflow import PublicationWorkflow
from app.agents.review_service import ReviewExecutionCoordinator
from app.api.app import create_app
from app.api.approval import ApprovalService
from app.core.config import (
    AgentGenerationSettings,
    ApiSettings,
    ApprovalSettings,
    ExecutionSettings,
    GitHubSettings,
    IndexingSettings,
    IngestionSettings,
)
from app.execution.models import (
    AttemptRecord,
    DockerExecutionConfig,
    FinalExecutionReport,
    PatchApplicationResult,
    TestCommandSelection,
    TestExecutionResult,
)
from app.ingestion.models import IngestionRecord
from app.models.approval import PublicationState, PullRequestRecord, SqliteApprovalStore, compute_patch_sha256
from app.models.execution import SqliteExecutionStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SqliteRepositoryStore
from app.rag.models import CodeChunk

_VALID_DIFF = (
    "diff --git a/tests/test_atomicwrites.py b/tests/test_atomicwrites.py\n"
    "--- a/tests/test_atomicwrites.py\n"
    "+++ b/tests/test_atomicwrites.py\n"
    "@@ -1,2 +1,5 @@\n"
    " def test_existing():\n"
    "     assert True\n"
    "+\n"
    "+def test_empty():\n"
    "+    assert '' == ''\n"
)


class _FakeIngestion:
    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace
        self.cleaned: list[Path] = []

    def ingest(self, request: object) -> IngestionRecord:
        self._workspace.mkdir(parents=True, exist_ok=True)
        return IngestionRecord(
            repository_url="https://github.com/untitaker/python-atomicwrites.git",
            resolved_commit_sha="4183999d9b7e81af85dee070d5311299bdf5164c",
            branch=None,
            workspace_path=self._workspace,
            operation_id=uuid4(),
        )

    def cleanup(self, record: IngestionRecord) -> None:
        self.cleaned.append(record.workspace_path)


class _FakeExecutionWorkflow:
    def __init__(self, *, succeed: bool = True) -> None:
        self.succeed = succeed
        self.calls = 0

    def run(self, **kwargs: object) -> FinalExecutionReport:
        self.calls += 1
        patch = kwargs["patch"]
        assert isinstance(patch, CandidatePatch)
        return FinalExecutionReport(
            repository_id=str(kwargs["repository_id"]),
            expected_commit_sha=str(kwargs["expected_commit_sha"]),
            patch_id=str(kwargs.get("patch_id") or "patch-1"),
            attempt=1,
            patch_application_status="applied",
            test_command_id="pytest",
            test_exit_code=0 if self.succeed else 1,
            execution_status="passed" if self.succeed else "failed",
            stdout="7 passed in 0.02s\n" if self.succeed else "1 failed\n",
            stderr="",
            duration_seconds=0.25,
            resource_limits=DockerExecutionConfig(),
            cleanup_status="cleaned",
            failure_category="none" if self.succeed else "test_failure",
            final_status="success" if self.succeed else "failed",
            attempts=(
                AttemptRecord(
                    attempt=1,
                    patch_id="patch-1",
                    patch=patch,
                    patch_application=PatchApplicationResult(applied=True, changed_paths=("tests/test_atomicwrites.py",)),
                    command_selection=TestCommandSelection(
                        supported=True,
                        command_id="pytest",
                        command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"),
                    ),
                    test_result=TestExecutionResult(
                        status="passed" if self.succeed else "failed",
                        exit_code=0 if self.succeed else 1,
                        duration_seconds=0.25,
                        container_cleaned=True,
                    ),
                ),
            ),
            final_patch=patch,
        )


class _FakeGitHubClient:
    def __init__(self, *, fail_pr: bool = False, pushed: set[str] | None = None) -> None:
        self.fail_pr = fail_pr
        self.created_prs = 0
        self.pushed = pushed if pushed is not None else set()

    def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
        if branch == "main":
            return "4183999d9b7e81af85dee070d5311299bdf5164c"
        if branch in self.pushed:
            return "deadbeef" * 5
        return None

    def find_open_pull_request(
        self,
        owner: str,
        repo: str,
        head_branch: str,
        base_branch: str,
        token: str,
        *,
        expected_commit_sha: str | None = None,
    ) -> PullRequestRecord | None:
        return None

    def create_pull_request(
        self,
        owner: str,
        repo: str,
        *,
        title: str,
        body: str,
        head_branch: str,
        base_branch: str,
        commit_sha: str,
        token: str,
    ) -> PullRequestRecord:
        if self.fail_pr:
            from app.core.errors import GitHubIntegrationError

            raise GitHubIntegrationError("GitHub PR creation failed: 502 Bad Gateway")
        self.created_prs += 1
        return PullRequestRecord(
            pr_number=42,
            pr_url="https://github.com/untitaker/python-atomicwrites/pull/42",
            head_branch=head_branch,
            base_branch=base_branch,
            commit_sha=commit_sha,
            created=True,
        )


class _FakePubGit:
    def __init__(self, pushed: set[str] | None = None) -> None:
        self.pushed_branches: list[str] = []
        self._pushed = pushed if pushed is not None else set()

    def prepare_workspace(self, source_workspace: Path, publication_root: Path, expected_commit_sha: str) -> Path:
        return source_workspace

    def create_branch(self, workspace: Path, branch_name: str, base_branch: str, base_commit_sha: str) -> None:
        return None

    def apply_and_commit(
        self,
        workspace: Path,
        unified_diff: str,
        allowed_paths: tuple[str, ...],
        commit_message: str,
        author_name: str = "RepoFixer",
        author_email: str = "repofixer@example.com",
    ) -> str:
        return "deadbeef" * 5

    def push_branch(
        self,
        workspace: Path,
        canonical_remote_url: str,
        branch_name: str,
        base_branch: str,
        token: str,
    ) -> None:
        if branch_name == base_branch:
            raise AssertionError("must never push to base branch")
        self.pushed_branches.append(branch_name)
        self._pushed.add(branch_name)

    def cleanup_workspace(self, workspace: Path, publication_root: Path) -> None:
        return None


def _publish_commit(repo_store: SqliteRepositoryStore, repo_id: UUID, commit_sha: str, worker_suffix: str = "1") -> None:
    chunk = CodeChunk.build(
        repository_id=str(repo_id),
        commit_sha=commit_sha,
        path="tests/test_atomicwrites.py",
        symbol_name="test_existing",
        symbol_type="function",
        parent_symbol=None,
        module_name="tests.test_atomicwrites",
        line_start=1,
        line_end=2,
        content="def test_existing():\n    assert True\n",
    )
    job = repo_store.enqueue_job(repo_id, requested_branch="main", requested_commit=commit_sha)
    repo_store.claim_queued_job(job.job_id, worker_id=f"w{worker_suffix}", attempt_token=f"tok{worker_suffix}", lease_ttl_seconds=60)
    repo_store.update_job_stage(
        job.job_id,
        worker_id=f"w{worker_suffix}",
        attempt_token=f"tok{worker_suffix}",
        lease_ttl_seconds=60,
        new_status="indexing",
    )
    repo_store.publish_ready_index(
        job_id=job.job_id,
        worker_id=f"w{worker_suffix}",
        attempt_token=f"tok{worker_suffix}",
        repository_id=repo_id,
        commit_sha=commit_sha,
        chunks=(chunk,),
        files_selected=1,
        parse_errors_count=0,
        skipped_secrets_count=0,
    )


def _build_test_app(
    tmp_path: Path,
    *,
    exec_succeed: bool = True,
    fail_pr: bool = False,
    token_present: bool = True,
) -> tuple[TestClient, UUID, SqliteRepositoryStore, SqlitePatchRunStore, SqliteExecutionStore, _FakeExecutionWorkflow, _FakeGitHubClient, _FakePubGit]:
    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    run_store = SqlitePatchRunStore(db_path)
    exec_store = SqliteExecutionStore(db_path)
    approval_store = SqliteApprovalStore(db_path)
    app_settings = ApprovalSettings(db_path=db_path)
    approval_service = ApprovalService(store=approval_store, settings=app_settings)

    repo, _ = repo_store.register_repository(
        full_name="untitaker/python-atomicwrites",
        canonical_url="https://github.com/untitaker/python-atomicwrites.git",
        default_branch="main",
    )
    _publish_commit(repo_store, repo.repository_id, "4183999d9b7e81af85dee070d5311299bdf5164c", "1")

    issue = IssueInput(
        title="Add tests for empty file handling",
        description="Add empty file handling tests.",
        repository_id=str(repo.repository_id),
    )
    record, _ = run_store.enqueue_run(
        repository_id=repo.repository_id,
        commit_sha="4183999d9b7e81af85dee070d5311299bdf5164c",
        issue=issue,
        max_pending_runs=8,
    )
    run_store.claim_run(record.run_id)
    run_store.complete_run(
        record.run_id,
        WorkflowResult(
            status="success",
            issue_analysis=IssueAnalysis(outcome="actionable", summary="Add empty test", category="test"),
            plan=FixPlan(
                proposed_change="Add empty test",
                changes=(PlannedChange(path="tests/test_atomicwrites.py", symbol_name="test_existing", reason="add", change_type="modify"),),
            ),
            patch=CandidatePatch(unified_diff=_VALID_DIFF, rationale="Add test_empty"),
            validation=PatchValidation(valid=True, changed_paths=("tests/test_atomicwrites.py",)),
            attempts=1,
        ),
    )

    pushed: set[str] = set()
    fake_exec = _FakeExecutionWorkflow(succeed=exec_succeed)
    fake_gh = _FakeGitHubClient(fail_pr=fail_pr, pushed=pushed)
    fake_git = _FakePubGit(pushed=pushed)
    fake_ingestion = _FakeIngestion(tmp_path / "ingested")
    gh_settings = GitHubSettings()
    token_env = {"GITHUB_TOKEN": "ghp_secret_test_token_value_123456"} if token_present else {}

    review_coord = ReviewExecutionCoordinator(
        patch_run_store=run_store,
        repository_store=repo_store,
        execution_store=exec_store,
        approval_service=approval_service,
        approval_store=approval_store,
        ingestion_service=fake_ingestion,  # type: ignore[arg-type]
        execution_workflow_factory=lambda: fake_exec,  # type: ignore[return-value]
        publication_workflow_factory=lambda: PublicationWorkflow(
            approval_service=approval_service,
            store=approval_store,
            github_client=fake_gh,  # type: ignore[arg-type]
            git_client=fake_git,  # type: ignore[arg-type]
            github_settings=gh_settings,
            token_provider=token_env,
        ),
    )

    app = create_app(
        api_settings=ApiSettings(allowed_origins=("http://127.0.0.1:3000",)),
        approval_settings=app_settings,
        indexing_settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        store=repo_store,
        patch_run_store=run_store,
        review_coordinator=review_coord,
        agent_settings=AgentGenerationSettings(),
        lock_path=tmp_path / "repofixer.lock",
        api_token="operator-secret-token",
        load_env=False,
    )
    return TestClient(app), record.run_id, repo_store, run_store, exec_store, fake_exec, fake_gh, fake_git


def test_1_all_m64_routes_require_api_token_and_existing_routes_work(tmp_path: Path) -> None:
    client, run_id, *_ = _build_test_app(tmp_path)
    with client:
        for method, path in (
            ("POST", f"/api/v1/runs/{run_id}/execute"),
            ("GET", f"/api/v1/runs/{run_id}/execution"),
            ("GET", f"/api/v1/runs/{run_id}/review"),
            ("POST", f"/api/v1/runs/{run_id}/approval"),
            ("POST", f"/api/v1/runs/{run_id}/publish"),
        ):
            res = client.request(method, path, json={}) if method == "POST" else client.request(method, path)
            assert res.status_code == 401
            bad = (
                client.request(method, path, headers={"Authorization": "Bearer wrong"}, json={})
                if method == "POST"
                else client.request(method, path, headers={"Authorization": "Bearer wrong"})
            )
            assert bad.status_code == 401

        auth = {"Authorization": "Bearer operator-secret-token"}
        assert client.get("/api/v1/repositories", headers=auth).status_code == 200
        assert client.get("/api/v1/runs", headers=auth).status_code == 200


def test_2_execution_lifecycle_duplicate_prevention_and_failure_handling(tmp_path: Path) -> None:
    client, run_id, _, run_store, exec_store, fake_exec, _, _ = _build_test_app(tmp_path, exec_succeed=True)
    auth = {"Authorization": "Bearer operator-secret-token"}
    with client:
        # Missing run -> 404
        assert client.post(f"/api/v1/runs/{uuid4()}/execute", headers=auth).status_code == 404
        assert client.get(f"/api/v1/runs/{run_id}/execution", headers=auth).status_code == 404

        # Execute succeeds
        res = client.post(f"/api/v1/runs/{run_id}/execute", headers=auth)
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "succeeded"
        assert body["test_command_id"] == "pytest"
        assert body["test_exit_code"] == 0
        assert body["patch_sha256"] == compute_patch_sha256(_VALID_DIFF)
        assert fake_exec.calls == 1

        # Duplicate execution blocked -> 409
        dup = client.post(f"/api/v1/runs/{run_id}/execute", headers=auth)
        assert dup.status_code == 409
        assert fake_exec.calls == 1

        # GET execution & review reflect persisted state
        got = client.get(f"/api/v1/runs/{run_id}/execution", headers=auth)
        assert got.status_code == 200 and got.json()["status"] == "succeeded"
        rev = client.get(f"/api/v1/runs/{run_id}/review", headers=auth)
        assert rev.status_code == 200
        assert rev.json()["execution"]["status"] == "succeeded"
        assert rev.json()["approval"] is None

    # Failing execution prevents approval
    client_fail, fail_run_id, *_ = _build_test_app(tmp_path / "fail", exec_succeed=False)
    with client_fail:
        f_res = client_fail.post(f"/api/v1/runs/{fail_run_id}/execute", headers=auth)
        assert f_res.status_code == 200
        assert f_res.json()["status"] == "failed"
        assert f_res.json()["test_exit_code"] == 1
        app_res = client_fail.post(f"/api/v1/runs/{fail_run_id}/approval", headers=auth, json={"decision": "approved"})
        assert app_res.status_code == 409
        assert app_res.json()["detail"]["code"] == "execution_required"


def test_3_approval_hash_commit_binding_and_duplicate_rejection(tmp_path: Path) -> None:
    client, run_id, repo_store, _, _, _, _, _ = _build_test_app(tmp_path, exec_succeed=True)
    auth = {"Authorization": "Bearer operator-secret-token"}
    expected_sha = compute_patch_sha256(_VALID_DIFF)
    with client:
        # Approval before execution -> 409
        pre = client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "approved"})
        assert pre.status_code == 409

        # Extra untrusted fields like actor rejected -> 422
        extra = client.post(
            f"/api/v1/runs/{run_id}/approval",
            headers=auth,
            json={"decision": "approved", "actor": "spoofed"},
        )
        assert extra.status_code == 422

        assert client.post(f"/api/v1/runs/{run_id}/execute", headers=auth).status_code == 200

        # Hash mismatch -> 409
        bad_hash = client.post(
            f"/api/v1/runs/{run_id}/approval",
            headers=auth,
            json={"decision": "approved", "expected_patch_sha256": "0" * 64},
        )
        assert bad_hash.status_code == 409
        assert bad_hash.json()["detail"]["code"] == "patch_hash_mismatch"

        # Commit mismatch -> 409
        bad_commit = client.post(
            f"/api/v1/runs/{run_id}/approval",
            headers=auth,
            json={"decision": "approved", "expected_base_commit_sha": "deadbeef"},
        )
        assert bad_commit.status_code == 409
        assert bad_commit.json()["detail"]["code"] == "base_commit_mismatch"

        # Valid approval -> 200
        ok = client.post(
            f"/api/v1/runs/{run_id}/approval",
            headers=auth,
            json={
                "decision": "approved",
                "comment": "Looks clean",
                "base_branch": "main",
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": "4183999d9b7e81af85dee070d5311299bdf5164c",
            },
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["status"] == "approved"
        assert data["actor"] == "operator"
        assert data["patch_sha256"] == expected_sha

        # Duplicate / conflicting approval rejected -> 409
        dup = client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "approved"})
        assert dup.status_code == 409
        assert dup.json()["detail"]["code"] == "duplicate_approval"
        conflict = client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "rejected"})
        assert conflict.status_code == 409


def test_4_publication_requires_approval_is_idempotent_and_protects_secrets(tmp_path: Path) -> None:
    client, run_id, repo_store, _, _, _, fake_gh, fake_git = _build_test_app(tmp_path, exec_succeed=True)
    auth = {"Authorization": "Bearer operator-secret-token"}
    with client:
        assert client.post(f"/api/v1/runs/{run_id}/execute", headers=auth).status_code == 200

        # Publish without approval -> 409
        unapproved = client.post(f"/api/v1/runs/{run_id}/publish", headers=auth)
        assert unapproved.status_code == 409
        assert unapproved.json()["detail"]["code"] == "approval_required"

        assert client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "approved"}).status_code == 200

        # Publish succeeds -> 200
        pub = client.post(f"/api/v1/runs/{run_id}/publish", headers=auth)
        assert pub.status_code == 200
        body = pub.json()
        assert body["status"] == "published", body
        assert body["pull_request_number"] == 42
        assert body["pull_request_url"] == "https://github.com/untitaker/python-atomicwrites/pull/42"
        assert "ghp_secret_test_token_value_123456" not in pub.text
        assert fake_gh.created_prs == 1
        assert len(fake_git.pushed_branches) == 1
        assert fake_git.pushed_branches[0] != "main"

        # Repeated publish is idempotent -> does not push or create duplicate PR
        pub2 = client.post(f"/api/v1/runs/{run_id}/publish", headers=auth)
        assert pub2.status_code == 200
        assert pub2.json()["pull_request_number"] == 42
        assert fake_gh.created_prs == 1
        assert len(fake_git.pushed_branches) == 1

    # Commit mismatch after approval -> 409
    client_c, run_id_c, repo_store_c, *_ = _build_test_app(tmp_path / "commit_drift", exec_succeed=True)
    with client_c:
        assert client_c.post(f"/api/v1/runs/{run_id_c}/execute", headers=auth).status_code == 200
        assert client_c.post(f"/api/v1/runs/{run_id_c}/approval", headers=auth, json={"decision": "approved"}).status_code == 200
        repo_id = repo_store_c.list_repositories()[0].repository_id
        _publish_commit(repo_store_c, repo_id, "1111111111111111111111111111111111111111", "2")
        drift = client_c.post(f"/api/v1/runs/{run_id_c}/publish", headers=auth)
        assert drift.status_code == 409
        assert drift.json()["detail"]["code"] == "base_commit_mismatch"

    # GitHub failure handled cleanly without leaking token
    client_err, run_id_err, *_ = _build_test_app(tmp_path / "gh_err", exec_succeed=True, fail_pr=True)
    with client_err:
        assert client_err.post(f"/api/v1/runs/{run_id_err}/execute", headers=auth).status_code == 200
        assert client_err.post(f"/api/v1/runs/{run_id_err}/approval", headers=auth, json={"decision": "approved"}).status_code == 200
        err_res = client_err.post(f"/api/v1/runs/{run_id_err}/publish", headers=auth)
        assert err_res.status_code == 502
        assert err_res.json()["detail"]["code"] == "publication_failed"
        assert "ghp_secret_test_token_value_123456" not in err_res.text
        persisted_review = client_err.get(f"/api/v1/runs/{run_id_err}/review", headers=auth)
        assert persisted_review.status_code == 200
        assert persisted_review.json()["publication"]["status"] == "failed"


def test_5_startup_reconciles_interrupted_running_executions(tmp_path: Path) -> None:
    db_path = tmp_path / "startup.db"
    exec_store = SqliteExecutionStore(db_path)
    rid = uuid4()
    exec_store.claim_execution(
        run_id=rid,
        repository_id=uuid4(),
        commit_sha="4183999d9b7e81af85dee070d5311299bdf5164c",
        patch_sha256="a" * 64,
    )
    reconciled = exec_store.reconcile_startup()
    assert reconciled == 1
    rec = exec_store.get_execution(rid)
    assert rec is not None
    assert rec.status == "failed"
    assert rec.error_code == "interrupted_by_restart"


def test_6_publication_identity_validation_concurrency_and_recovery(tmp_path: Path) -> None:
    auth = {"Authorization": "Bearer operator-secret-token"}
    expected_sha = compute_patch_sha256(_VALID_DIFF)
    expected_commit = "4183999d9b7e81af85dee070d5311299bdf5164c"

    # 1. Identity mismatches reject before GitHub writes, valid PublishRunRequest succeeds
    client, run_id, _, _, _, _, fake_gh, fake_git = _build_test_app(tmp_path / "identity", exec_succeed=True)
    with client:
        assert client.post(f"/api/v1/runs/{run_id}/execute", headers=auth).status_code == 200
        app_res = client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "approved"})
        assert app_res.status_code == 200
        approval_id = app_res.json()["approval_id"]

        bad_patch = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id,
                "expected_patch_sha256": "0" * 64,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert bad_patch.status_code == 409
        assert bad_patch.json()["detail"]["code"] == "patch_hash_mismatch"

        bad_commit = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id,
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": "deadbeef1234",
            },
        )
        assert bad_commit.status_code == 409
        assert bad_commit.json()["detail"]["code"] == "base_commit_mismatch"

        bad_approval = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": str(uuid4()),
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert bad_approval.status_code == 409
        assert bad_approval.json()["detail"]["code"] == "approval_id_mismatch"
        assert fake_gh.created_prs == 0
        assert len(fake_git.pushed_branches) == 0

        # 2. Concurrent publication guard
        approval_store = client.app.state.review_coordinator._approval_store
        _, claimed = approval_store.claim_publication(UUID(approval_id))
        assert claimed is True
        concurrent = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id,
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert concurrent.status_code == 409
        assert concurrent.json()["detail"]["code"] == "publication_in_progress"
        assert fake_gh.created_prs == 0

        # Release guard back to failed, then publish with exact matching identity
        in_prog = approval_store.get_publication(UUID(approval_id))
        assert in_prog is not None
        approval_store.save_publication(in_prog.model_copy(update={"status": "failed"}))

        ok = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id,
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert ok.status_code == 200
        assert ok.json()["status"] == "published"
        assert ok.json()["pull_request_number"] == 42

    # 3. Interrupted publication recovery: fail PR creation after push, then recover without re-pushing
    client_r, run_id_r, _, _, _, _, fake_gh_r, fake_git_r = _build_test_app(
        tmp_path / "recover", exec_succeed=True, fail_pr=True
    )
    with client_r:
        assert client_r.post(f"/api/v1/runs/{run_id_r}/execute", headers=auth).status_code == 200
        app_r = client_r.post(f"/api/v1/runs/{run_id_r}/approval", headers=auth, json={"decision": "approved"})
        assert app_r.status_code == 200
        approval_id_r = app_r.json()["approval_id"]

        first_try = client_r.post(
            f"/api/v1/runs/{run_id_r}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id_r,
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert first_try.status_code == 502
        assert len(fake_git_r.pushed_branches) == 1
        assert fake_gh_r.created_prs == 0

        fake_gh_r.fail_pr = False
        recovered = client_r.post(
            f"/api/v1/runs/{run_id_r}/publish",
            headers=auth,
            json={
                "expected_approval_id": approval_id_r,
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert recovered.status_code == 200
        assert recovered.json()["status"] == "published"
        assert len(fake_git_r.pushed_branches) == 1
        assert fake_gh_r.created_prs == 1


def test_7_publication_startup_reconciliation_preserves_steps_and_resumes(tmp_path: Path) -> None:
    auth = {"Authorization": "Bearer operator-secret-token"}
    expected_sha = compute_patch_sha256(_VALID_DIFF)
    expected_commit = "4183999d9b7e81af85dee070d5311299bdf5164c"

    client, run_id, _, _, _, _, fake_gh, fake_git = _build_test_app(tmp_path / "startup_pub", exec_succeed=True)
    with client:
        assert client.post(f"/api/v1/runs/{run_id}/execute", headers=auth).status_code == 200
        app_res = client.post(f"/api/v1/runs/{run_id}/approval", headers=auth, json={"decision": "approved"})
        assert app_res.status_code == 200
        approval_id = UUID(app_res.json()["approval_id"])

        approval_store = client.app.state.review_coordinator._approval_store
        # Simulate a backend crash after push + remote verification succeeded, leaving status=in_progress
        approval_store.save_publication(
            PublicationState(
                approval_id=approval_id,
                status="in_progress",
                completed_steps=(
                    "approval_verified",
                    "branch_created",
                    "patch_applied",
                    "commit_created",
                    "branch_pushed",
                    "remote_verified",
                ),
                branch_name="repofixer/run-test-abcd1234",
                commit_sha="deadbeef1234",
                remote_sha="deadbeef1234",
                updated_at=datetime.now(timezone.utc),
            )
        )

        # Startup reconciliation releases in_progress lock while preserving completed_steps
        reconciled = client.app.state.review_coordinator.startup()
        assert reconciled == 1
        # Second startup reconciliation is idempotent (0 remaining in_progress rows)
        assert client.app.state.review_coordinator.startup() == 0

        after_startup = approval_store.get_publication(approval_id)
        assert after_startup is not None
        assert after_startup.status == "failed"
        assert "branch_pushed" in after_startup.completed_steps
        assert "remote_verified" in after_startup.completed_steps
        assert after_startup.branch_name == "repofixer/run-test-abcd1234"

        # Resuming publication completes PR creation without re-pushing
        resumed = client.post(
            f"/api/v1/runs/{run_id}/publish",
            headers=auth,
            json={
                "expected_approval_id": str(approval_id),
                "expected_patch_sha256": expected_sha,
                "expected_base_commit_sha": expected_commit,
            },
        )
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "published"
        assert resumed.json()["pull_request_number"] == 42
        assert len(fake_git.pushed_branches) == 0
        assert fake_gh.created_prs == 1

        # Simulate crash right after pull_request_created -> reconciles directly to completed
        approval_store.save_publication(
            PublicationState(
                approval_id=approval_id,
                status="in_progress",
                completed_steps=(
                    "approval_verified",
                    "branch_created",
                    "patch_applied",
                    "commit_created",
                    "branch_pushed",
                    "remote_verified",
                    "pull_request_created",
                ),
                branch_name="repofixer/run-done-12345678",
                commit_sha="cafebabe1234",
                remote_sha="cafebabe1234",
                pull_request=PullRequestRecord(
                    pr_number=99,
                    pr_url="https://github.com/untitaker/python-atomicwrites/pull/99",
                    head_branch="repofixer/run-done-12345678",
                    base_branch="main",
                    commit_sha="cafebabe1234",
                    created=True,
                ),
                updated_at=datetime.now(timezone.utc),
            )
        )
        assert approval_store.reconcile_publication_startup() == 1
        reconciled2 = approval_store.get_publication(approval_id)
        assert reconciled2 is not None
        assert reconciled2.status == "completed"
        assert reconciled2.pull_request is not None
        assert reconciled2.pull_request.pr_number == 99
