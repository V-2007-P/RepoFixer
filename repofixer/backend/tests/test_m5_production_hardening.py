"""Production-hardening tests for M5 approval invalidation, PR timeout recovery, concurrency, and rate limits."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from email.message import Message
import io
import json
from pathlib import Path
import shutil
import threading
import time
import urllib.error
from uuid import uuid4

import pytest

from app.agents.models import CandidatePatch
from app.agents.publication_workflow import PublicationWorkflow
from app.api.approval import (
    ApprovalApiBoundary,
    ApprovalService,
    AuthenticatedActor,
    CreateApprovalRequestPayload,
    TokenAuthenticator,
)
from app.core.config import ApprovalSettings, GitHubSettings, INTERNAL_PUBLICATION_BASE
from app.core.errors import GitHubIntegrationError
from app.execution.models import DockerExecutionConfig, FinalExecutionReport
from app.integrations.github import GitHubHttpClient
from app.models.approval import PullRequestRecord, SqliteApprovalStore


def _passing_report(repo_id: str, commit_sha: str, diff: str) -> FinalExecutionReport:
    return FinalExecutionReport(
        repository_id=repo_id,
        expected_commit_sha=commit_sha,
        patch_id="patch-1",
        attempt=1,
        patch_application_status="applied",
        test_command_id="pytest",
        test_exit_code=0,
        execution_status="passed",
        duration_seconds=0.2,
        resource_limits=DockerExecutionConfig(),
        cleanup_status="cleaned",
        failure_category="none",
        final_status="success",
        final_patch=CandidatePatch(unified_diff=diff, rationale="fix bug"),
    )


_DIFF_A = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1 +1 @@\n"
    "-x = 1\n"
    "+x = 2\n"
)

_DIFF_B = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1 +1 @@\n"
    "-x = 1\n"
    "+x = 3\n"
)


class _HardeningFakeGit:
    def __init__(self) -> None:
        self.push_calls = 0
        self.commit_calls = 0
        self.branch_calls = 0
        self.head_sha = "c" * 40

    def prepare_workspace(self, source_workspace: Path, publication_root: Path, base_commit_sha: str) -> Path:
        ws = publication_root / f"pub-{uuid4().hex[:8]}"
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def create_branch(self, workspace: Path, branch_name: str, base_branch: str, base_commit_sha: str) -> None:
        self.branch_calls += 1

    def apply_and_commit(self, workspace: Path, unified_diff: str, allowed_paths: tuple[str, ...], commit_message: str) -> str:
        self.commit_calls += 1
        return self.head_sha

    def push_branch(self, workspace: Path, canonical_remote_url: str, branch_name: str, base_branch: str, token: str) -> None:
        self.push_calls += 1

    def cleanup_workspace(self, workspace: Path, publication_root: Path) -> None:
        pass


class _TimeoutRecoveryGitHub:
    def __init__(self, base_sha: str, *, pr_created_before_timeout: bool) -> None:
        self.base_sha = base_sha
        self.pr_created_before_timeout = pr_created_before_timeout
        self.remote_branches: dict[str, str] = {"main": base_sha}
        self.open_prs: list[PullRequestRecord] = []
        self.create_pr_calls = 0
        self.timed_out_once = False

    def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
        return self.remote_branches.get(branch)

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
        for pr in self.open_prs:
            if pr.head_branch == head_branch and pr.base_branch == base_branch:
                return pr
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
        self.create_pr_calls += 1
        self.remote_branches[head_branch] = commit_sha
        pr = PullRequestRecord(
            pr_number=101,
            pr_url=f"https://github.com/{owner}/{repo}/pull/101",
            head_branch=head_branch,
            base_branch=base_branch,
            commit_sha=commit_sha,
            created=True,
        )
        if not self.timed_out_once:
            self.timed_out_once = True
            if self.pr_created_before_timeout:
                self.open_prs.append(pr.model_copy(update={"created": False}))
            raise GitHubIntegrationError("GitHub API network or timeout error")
        self.open_prs.append(pr)
        return pr


def test_1_push_succeeds_pr_response_times_out_recovers_without_duplicate_pr(tmp_path: Path) -> None:
    base_sha = "a" * 40
    for pr_created_before_timeout in (True, False):
        sub = tmp_path / f"case-{pr_created_before_timeout}"
        sub.mkdir()
        db_path = sub / "approval.db"
        pub_root = INTERNAL_PUBLICATION_BASE / f"hardening-t1-{uuid4().hex[:8]}"
        src = sub / "src"
        src.mkdir()
        try:
            store = SqliteApprovalStore(db_path)
            service = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path))
            api = ApprovalApiBoundary(
                service,
                TokenAuthenticator({"tok": AuthenticatedActor(actor_id="reviewer-1", role="reviewer")}),
            )
            report = _passing_report("repo-1", base_sha, _DIFF_A)
            req_resp = api.create_approval_request(
                "tok",
                CreateApprovalRequestPayload(
                    canonical_repository_url="https://github.com/owner/repo.git",
                    issue_reference="issue-1",
                    base_branch="main",
                    allowed_paths=("app.py",),
                    patch_summary="fix bug",
                    execution_report_id=str(uuid4()),
                    execution_report=report,
                ),
            )
            approval_id = req_resp.request.approval_id
            api.approve_request("tok", approval_id, comment="lgtm")

            gh = _TimeoutRecoveryGitHub(base_sha, pr_created_before_timeout=pr_created_before_timeout)
            git = _HardeningFakeGit()
            orig_push = git.push_branch

            def _push(ws, url, branch, base, tok):
                orig_push(ws, url, branch, base, tok)
                gh.remote_branches[branch] = git.head_sha

            git.push_branch = _push  # type: ignore[method-assign]

            wf = PublicationWorkflow(
                approval_service=service,
                store=store,
                github_client=gh,
                git_client=git,
                github_settings=GitHubSettings(publication_root=pub_root),
                token_provider={"GITHUB_TOKEN": "ghp_test"},
            )

            res1 = wf.run(
                source_workspace=src,
                execution_report=report,
                repository_id="repo-1",
                current_unified_diff=_DIFF_A,
                approval_id=approval_id,
            )
            assert res1.status == "failed"
            assert git.push_calls == 1

            res2 = wf.run(
                source_workspace=src,
                execution_report=report,
                repository_id="repo-1",
                current_unified_diff=_DIFF_A,
                approval_id=approval_id,
            )
            assert res2.status == "published"
            assert res2.pull_request is not None
            assert res2.pull_request.pr_number == 101
            assert git.push_calls == 1
            if pr_created_before_timeout:
                assert gh.create_pr_calls == 1
            else:
                assert gh.create_pr_calls == 2
        finally:
            shutil.rmtree(pub_root, ignore_errors=True)


def test_2_concurrent_publication_allows_exactly_one_pr(tmp_path: Path) -> None:
    db_path = tmp_path / "approval.db"
    pub_root = INTERNAL_PUBLICATION_BASE / f"hardening-t2-{uuid4().hex[:8]}"
    src = tmp_path / "src"
    src.mkdir()
    base_sha = "b" * 40
    try:
        store = SqliteApprovalStore(db_path)
        service = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path))
        api = ApprovalApiBoundary(
            service,
            TokenAuthenticator({"tok": AuthenticatedActor(actor_id="reviewer-1", role="reviewer")}),
        )
        report = _passing_report("repo-conc", base_sha, _DIFF_A)
        req = api.create_approval_request(
            "tok",
            CreateApprovalRequestPayload(
                canonical_repository_url="https://github.com/owner/repo.git",
                issue_reference="issue-conc",
                base_branch="main",
                allowed_paths=("app.py",),
                patch_summary="fix bug",
                execution_report_id=str(uuid4()),
                execution_report=report,
            ),
        ).request
        api.approve_request("tok", req.approval_id, comment="ok")

        gh = _TimeoutRecoveryGitHub(base_sha, pr_created_before_timeout=False)
        gh.timed_out_once = True
        git = _HardeningFakeGit()
        orig_push = git.push_branch

        def _push(ws, url, branch, base, tok):
            orig_push(ws, url, branch, base, tok)
            gh.remote_branches[branch] = git.head_sha

        git.push_branch = _push  # type: ignore[method-assign]
        barrier = threading.Barrier(2)

        def _publish_once() -> tuple[bool, str | None]:
            barrier.wait(timeout=5)
            _, claimed = store.claim_publication(req.approval_id)
            if not claimed:
                return False, "publication_in_progress"
            time.sleep(0.05)
            wf = PublicationWorkflow(
                approval_service=service,
                store=store,
                github_client=gh,
                git_client=git,
                github_settings=GitHubSettings(publication_root=pub_root),
                token_provider={"GITHUB_TOKEN": "ghp_test"},
            )
            res = wf.run(
                source_workspace=src,
                execution_report=report,
                repository_id="repo-conc",
                current_unified_diff=_DIFF_A,
                approval_id=req.approval_id,
            )
            return True, res.pull_request.pr_url if res.pull_request else res.status

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_publish_once)
            f2 = pool.submit(_publish_once)
            r1, r2 = f1.result(), f2.result()

        winners = [r for r in (r1, r2) if r[0]]
        losers = [r for r in (r1, r2) if not r[0]]
        assert len(winners) == 1
        assert len(losers) == 1
        assert losers[0][1] == "publication_in_progress"
        assert winners[0][1] == "https://github.com/owner/repo/pull/101"
        assert git.push_calls == 1
        assert gh.create_pr_calls == 1
    finally:
        shutil.rmtree(pub_root, ignore_errors=True)


def test_3_approval_invalidation_on_patch_sha_or_base_commit_change(tmp_path: Path) -> None:
    base_sha = "d" * 40
    for mode in ("patch_changed", "base_changed"):
        sub = tmp_path / mode
        sub.mkdir()
        db_path = sub / "approval.db"
        pub_root = INTERNAL_PUBLICATION_BASE / f"hardening-t3-{uuid4().hex[:8]}"
        src = sub / "src"
        src.mkdir()
        try:
            store = SqliteApprovalStore(db_path)
            service = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path))
            api = ApprovalApiBoundary(
                service,
                TokenAuthenticator({"tok": AuthenticatedActor(actor_id="reviewer-1", role="reviewer")}),
            )
            report = _passing_report("repo-inv", base_sha, _DIFF_A)
            req = api.create_approval_request(
                "tok",
                CreateApprovalRequestPayload(
                    canonical_repository_url="https://github.com/owner/repo.git",
                    issue_reference="issue-inv",
                    base_branch="main",
                    allowed_paths=("app.py",),
                    patch_summary="fix bug",
                    execution_report_id=str(uuid4()),
                    execution_report=report,
                ),
            ).request
            api.approve_request("tok", req.approval_id, comment="approved v1")

            remote_base = base_sha if mode == "patch_changed" else ("e" * 40)
            diff_to_pub = _DIFF_B if mode == "patch_changed" else _DIFF_A

            gh = _TimeoutRecoveryGitHub(remote_base, pr_created_before_timeout=False)
            git = _HardeningFakeGit()
            wf = PublicationWorkflow(
                approval_service=service,
                store=store,
                github_client=gh,
                git_client=git,
                github_settings=GitHubSettings(publication_root=pub_root),
                token_provider={"GITHUB_TOKEN": "ghp_test"},
            )

            res = wf.run(
                source_workspace=src,
                execution_report=report,
                repository_id="repo-inv",
                current_unified_diff=diff_to_pub,
                approval_id=req.approval_id,
            )
            assert res.status == "stale"
            assert res.approval.status == "stale"
            assert git.push_calls == 0
            assert gh.create_pr_calls == 0

            gh.remote_branches["main"] = base_sha
            retry_res = wf.run(
                source_workspace=src,
                execution_report=report,
                repository_id="repo-inv",
                current_unified_diff=_DIFF_A,
                approval_id=req.approval_id,
            )
            assert retry_res.status == "stale"
            assert git.push_calls == 0
        finally:
            shutil.rmtree(pub_root, ignore_errors=True)


def _http_error(code: int, *, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(
        url="https://api.github.com/repos/owner/repo/pulls",
        code=code,
        msg="error",
        hdrs=msg,
        fp=io.BytesIO(b'{"message": "rate limit exceeded"}'),
    )


class _FakeOkResponse:
    status = 200

    def __init__(self, payload: dict[str, object]) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeOkResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_4_github_rate_limit_safe_get_retry_no_post_retry_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "ghp_super_secret_hardening_token_98765"
    client = GitHubHttpClient(GitHubSettings(api_base_url="https://api.github.com"))

    get_calls = 0

    def _get_retry_ok(*args, **kwargs):
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            raise _http_error(429, headers={"Retry-After": "0"})
        return _FakeOkResponse({"commit": {"sha": "f" * 40}})

    monkeypatch.setattr("urllib.request.urlopen", _get_retry_ok)
    sha = client.get_branch_head("owner", "repo", "main", secret_token)
    assert sha == "f" * 40
    assert get_calls == 2

    def _get_large_wait(*args, **kwargs):
        raise _http_error(429, headers={"Retry-After": "60"})

    monkeypatch.setattr("urllib.request.urlopen", _get_large_wait)
    with pytest.raises(GitHubIntegrationError) as exc_get:
        client.get_branch_head("owner", "repo", "main", secret_token)
    assert "rate limit exceeded (HTTP 429)" in str(exc_get.value)
    assert "retry after 60s" in str(exc_get.value)
    assert secret_token not in str(exc_get.value)

    post_calls = 0

    def _post_rate_limited(*args, **kwargs):
        nonlocal post_calls
        post_calls += 1
        raise _http_error(403, headers={"X-RateLimit-Remaining": "0", "Retry-After": "0"})

    monkeypatch.setattr("urllib.request.urlopen", _post_rate_limited)
    with pytest.raises(GitHubIntegrationError) as exc_post:
        client.create_pull_request(
            "owner",
            "repo",
            title="t",
            body="b",
            head_branch="repofixer/x",
            base_branch="main",
            commit_sha="a" * 40,
            token=secret_token,
        )
    assert post_calls == 1
    assert "rate limit exceeded (HTTP 403)" in str(exc_post.value)
    assert secret_token not in str(exc_post.value)
