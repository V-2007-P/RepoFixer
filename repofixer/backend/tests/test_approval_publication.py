"""Security, authorization, idempotency, and recovery tests for Milestone 5."""

from __future__ import annotations

import io
import json
import logging
import multiprocessing
import os
import stat
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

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
from app.core.config import ApprovalSettings, GitHubSettings, INTERNAL_PUBLICATION_BASE, INTERNAL_STATE_BASE
from app.core.errors import ApprovalAuthError, GitHubIntegrationError, PublicationError
from app.execution.models import DockerExecutionConfig, FinalExecutionReport
from app.integrations.github import GitHubHttpClient, SubprocessPublicationGit
from app.models.approval import PullRequestRecord, SqliteApprovalStore


def _diff(body: str = "    return a + b") -> str:
    return (
        "diff --git a/src/calc.py b/src/calc.py\n"
        "--- a/src/calc.py\n"
        "+++ b/src/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        f"+{body}\n"
    )


def _init_repo(repo_dir: Path) -> str:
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
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _report(sha: str, diff_text: str | None = None) -> FinalExecutionReport:
    return FinalExecutionReport(
        repository_id="owner/repo",
        expected_commit_sha=sha,
        patch_id="patch-1",
        attempt=1,
        patch_application_status="applied",
        test_command_id="python_unittest",
        test_exit_code=0,
        execution_status="passed",
        stdout="Ran 1 test in 0.001s\nOK",
        stderr="",
        duration_seconds=0.1,
        resource_limits=DockerExecutionConfig(),
        cleanup_status="cleaned",
        failure_category="none",
        final_status="success",
        final_patch=CandidatePatch(unified_diff=diff_text or _diff(), rationale="fix add"),
    )


def _payload(sha: str, diff_text: str | None = None) -> CreateApprovalRequestPayload:
    return CreateApprovalRequestPayload(
        canonical_repository_url="https://github.com/owner/repo",
        issue_reference="#42",
        base_branch="main",
        allowed_paths=("src/calc.py",),
        patch_summary="Fix subtraction bug in add()",
        execution_report_id="exec-1",
        execution_report=_report(sha, diff_text),
    )


class _FakeClock:
    def __init__(self, current: datetime | None = None) -> None:
        self.current = current or datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class _FakeGitHub:
    def __init__(
        self,
        *,
        base_sha: str,
        existing_branch_sha: str | None = None,
        existing_pr: PullRequestRecord | None = None,
        fail_pr: bool = False,
        permission_error: bool = False,
    ) -> None:
        self.base_sha = base_sha
        self.remote_branches: dict[str, str] = {"main": base_sha}
        if existing_branch_sha:
            self.remote_branches[existing_branch_sha] = base_sha
        self.existing_pr = existing_pr
        self.fail_pr = fail_pr
        self.permission_error = permission_error
        self.pr_calls = 0

    def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
        if self.permission_error:
            raise GitHubIntegrationError("GitHub authorization failed (HTTP 403); check token permissions")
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
        return self.existing_pr

    def create_pull_request(self, owner: str, repo: str, *, title: str, body: str, head_branch: str, base_branch: str, commit_sha: str, token: str) -> PullRequestRecord:
        if self.fail_pr:
            raise GitHubIntegrationError("GitHub API request failed (HTTP 502)")
        self.pr_calls += 1
        pr = PullRequestRecord(
            pr_number=101,
            pr_url=f"https://github.com/{owner}/{repo}/pull/101",
            head_branch=head_branch,
            base_branch=base_branch,
            commit_sha=commit_sha,
            created=True,
        )
        self.existing_pr = pr.model_copy(update={"created": False})
        return pr


class _FakePubGit:
    def __init__(self, *, fail_push: bool = False, github: _FakeGitHub | None = None) -> None:
        self.fail_push = fail_push
        self.github = github
        self.pushed: list[str] = []
        self.commits = 0
        self.cleaned = 0

    def prepare_workspace(self, source_workspace: Path, publication_root: Path, base_commit_sha: str) -> Path:
        return publication_root / "pub-fake"

    def create_branch(self, workspace: Path, branch_name: str, base_branch: str, base_commit_sha: str) -> None:
        if branch_name == base_branch:
            raise PublicationError("refusing to target base branch")

    def apply_and_commit(self, workspace: Path, unified_diff: str, allowed_paths: tuple[str, ...], commit_message: str) -> str:
        self.commits += 1
        return "commit-sha-123"

    def push_branch(self, workspace: Path, canonical_remote_url: str, branch_name: str, base_branch: str, token: str) -> None:
        if self.fail_push:
            raise GitHubIntegrationError("network push error")
        self.pushed.append(branch_name)
        if self.github is not None:
            self.github.remote_branches[branch_name] = "commit-sha-123"

    def cleanup_workspace(self, workspace: Path, publication_root: Path) -> None:
        self.cleaned += 1


def _setup_env(suffix: str, db_dir: Path, clock: _FakeClock | None = None):
    db_path = db_dir / "repofixer.db"
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{suffix}"
    store = SqliteApprovalStore(db_path)
    clk = clock or _FakeClock()
    service = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path), clock=clk)
    auth = TokenAuthenticator({"op-secret-token": AuthenticatedActor(actor_id="alice", role="reviewer")})
    api = ApprovalApiBoundary(service, auth)
    gh_settings = GitHubSettings(publication_root=pub_root)
    return store, service, api, gh_settings, clk


def test_1_to_6_approval_states_gate_publication(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    store, service, api, gh_settings, clk = _setup_env(uuid4().hex[:8], tmp_path)
    gh = _FakeGitHub(base_sha=sha)
    git = _FakePubGit(github=gh)
    wf = PublicationWorkflow(
        approval_service=service,
        store=store,
        github_client=gh,
        git_client=git,
        github_settings=gh_settings,
        token_provider={"GITHUB_TOKEN": "ghp_synthetic_test_token"},
    )

    with pytest.raises(ApprovalAuthError):
        api.get_approval_history(None)
    with pytest.raises(ApprovalAuthError):
        api.approve_request("wrong-token", uuid4())

    created = api.create_approval_request("op-secret-token", _payload(sha)).request
    r_pending = wf.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=created.approval_id)
    assert r_pending.status == "pending_approval"
    assert not git.pushed and gh.pr_calls == 0

    api.reject_request("op-secret-token", created.approval_id, "not needed")
    r_rejected = wf.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=created.approval_id)
    assert r_rejected.status == "rejected"
    assert not git.pushed and gh.pr_calls == 0

    created2 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return a + b + 0"))).request
    api.request_changes("op-secret-token", created2.approval_id, "add docstring")
    r_changes = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return a + b + 0")), repository_id="owner/repo", current_unified_diff=_diff("    return a + b + 0"), approval_id=created2.approval_id)
    assert r_changes.status == "changes_requested"
    assert not git.pushed

    created3 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return (a + b)"))).request
    clk.advance(4000)
    r_expired = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return (a + b)")), repository_id="owner/repo", current_unified_diff=_diff("    return (a + b)"), approval_id=created3.approval_id)
    assert r_expired.status == "expired"
    assert not git.pushed

    created4 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return int(a + b)"))).request
    api.approve_request("op-secret-token", created4.approval_id, "lgtm")
    service.mark_stale(created4.approval_id, "manually invalidated")
    r_stale = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return int(a + b)")), repository_id="owner/repo", current_unified_diff=_diff("    return int(a + b)"), approval_id=created4.approval_id)
    assert r_stale.status == "stale"
    assert not git.pushed

    created5 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return (a) + (b)"))).request
    api.approve_request("op-secret-token", created5.approval_id, "approved")
    r_ok = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return (a) + (b)")), repository_id="owner/repo", current_unified_diff=_diff("    return (a) + (b)"), approval_id=created5.approval_id)
    assert r_ok.status == "published"
    assert r_ok.pull_request is not None and r_ok.pull_request.pr_number == 101
    assert len(git.pushed) == 1 and gh.pr_calls == 1


def test_7_to_9_patch_hash_base_commit_and_repo_mismatch_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    store, service, api, gh_settings, _ = _setup_env(uuid4().hex[:8], tmp_path)
    gh = _FakeGitHub(base_sha=sha)
    git = _FakePubGit(github=gh)
    wf = PublicationWorkflow(approval_service=service, store=store, github_client=gh, git_client=git, github_settings=gh_settings, token_provider={"GITHUB_TOKEN": "tok"})

    req = api.create_approval_request("op-secret-token", _payload(sha)).request
    api.approve_request("op-secret-token", req.approval_id, "ok")

    r_hash = wf.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff("    return a * b"), approval_id=req.approval_id)
    assert r_hash.status == "stale"
    assert not git.pushed

    req2 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return a + b + 1"))).request
    api.approve_request("op-secret-token", req2.approval_id, "ok")
    gh.remote_branches["main"] = "newer-commit-sha"
    r_commit = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return a + b + 1")), repository_id="owner/repo", current_unified_diff=_diff("    return a + b + 1"), approval_id=req2.approval_id)
    assert r_commit.status == "stale"

    gh.remote_branches["main"] = sha
    req3 = api.create_approval_request("op-secret-token", _payload(sha, _diff("    return a + b + 2"))).request
    api.approve_request("op-secret-token", req3.approval_id, "ok")
    r_repo = wf.run(source_workspace=repo, execution_report=_report(sha, _diff("    return a + b + 2")), repository_id="other/repo", current_unified_diff=_diff("    return a + b + 2"), approval_id=req3.approval_id)
    assert r_repo.status == "failed"


def test_10_to_13_token_missing_redacted_never_in_docker_and_permissions(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    store, service, api, gh_settings, _ = _setup_env(uuid4().hex[:8], tmp_path)
    req = api.create_approval_request("op-secret-token", _payload(sha)).request
    api.approve_request("op-secret-token", req.approval_id, "ok")

    wf_missing = PublicationWorkflow(approval_service=service, store=store, github_client=_FakeGitHub(base_sha=sha), git_client=_FakePubGit(), github_settings=gh_settings, token_provider={})
    r_missing = wf_missing.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=req.approval_id)
    assert r_missing.status == "blocked"

    secret_token = "ghp_super_secret_do_not_log_12345"
    with caplog.at_level(logging.DEBUG):
        wf_perm = PublicationWorkflow(approval_service=service, store=store, github_client=_FakeGitHub(base_sha=sha, permission_error=True), git_client=_FakePubGit(), github_settings=gh_settings, token_provider={"GITHUB_TOKEN": secret_token})
        r_perm = wf_perm.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=req.approval_id)
        assert r_perm.status == "failed"
    assert secret_token not in caplog.text
    assert secret_token not in (r_perm.failure_reason or "")
    assert secret_token not in DockerExecutionConfig().model_dump_json()


def test_14_to_18_git_branch_safety_no_force_push_and_approved_files_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{uuid4().hex[:8]}"
    git = SubprocessPublicationGit()
    ws = git.prepare_workspace(repo, pub_root, sha)
    try:
        with pytest.raises(PublicationError, match="base branch"):
            git.create_branch(ws, "main", "main", sha)
        git.create_branch(ws, "repofixer/fix-42", "main", sha)
        with pytest.raises(PublicationError, match="already exists"):
            git.create_branch(ws, "repofixer/fix-42", "main", sha)

        (ws / "unapproved.py").write_text("bad = True\n", encoding="utf-8")
        with pytest.raises(PublicationError, match="unapproved"):
            git.apply_and_commit(ws, _diff(), ("src/calc.py",), "fix")
        (ws / "unapproved.py").unlink()
        subprocess.run(["git", "-C", str(ws), "checkout", "--", "src/calc.py"], check=True, capture_output=True)

        commit_sha = git.apply_and_commit(ws, _diff(), ("src/calc.py",), "fix #42")
        assert len(commit_sha) == 40
        assert "return a - b" in (repo / "src" / "calc.py").read_text(encoding="utf-8")

        with pytest.raises(PublicationError, match="base branch"):
            git.push_branch(ws, "https://github.com/owner/repo", "main", "main", "tok")
    finally:
        git.cleanup_workspace(ws, pub_root)


def test_19_to_24_recovery_idempotency_duplicates_and_restart_resilience(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    suffix = uuid4().hex[:8]
    db_path = tmp_path / "repofixer.db"
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{suffix}"

    store1 = SqliteApprovalStore(db_path)
    service1 = ApprovalService(store=store1, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    auth = TokenAuthenticator({"op-secret-token": AuthenticatedActor(actor_id="alice", role="reviewer")})
    api1 = ApprovalApiBoundary(service1, auth)

    first = api1.create_approval_request("op-secret-token", _payload(sha))
    second = api1.create_approval_request("op-secret-token", _payload(sha))
    assert first.created is True and second.created is False
    assert first.request.approval_id == second.request.approval_id

    store2 = SqliteApprovalStore(db_path)
    service2 = ApprovalService(store=store2, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    api2 = ApprovalApiBoundary(service2, auth)
    loaded = api2.get_approval_request("op-secret-token", first.request.approval_id).request
    assert loaded.status == "pending"

    api2.approve_request("op-secret-token", loaded.approval_id, "approved after restart")
    gh = _FakeGitHub(base_sha=sha, fail_pr=True)
    git = _FakePubGit(github=gh)
    wf_fail_pr = PublicationWorkflow(approval_service=service2, store=store2, github_client=gh, git_client=git, github_settings=GitHubSettings(publication_root=pub_root), token_provider={"GITHUB_TOKEN": "tok"})
    res_fail = wf_fail_pr.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=loaded.approval_id)
    assert res_fail.status == "failed"
    assert res_fail.publication is not None
    assert "branch_pushed" in res_fail.publication.completed_steps
    assert "remote_verified" in res_fail.publication.completed_steps
    assert git.commits == 1 and len(git.pushed) == 1

    gh.fail_pr = False
    wf_resume = PublicationWorkflow(approval_service=service2, store=store2, github_client=gh, git_client=git, github_settings=GitHubSettings(publication_root=pub_root), token_provider={"GITHUB_TOKEN": "tok"})
    res_ok = wf_resume.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=loaded.approval_id)
    assert res_ok.status == "published"
    assert res_ok.pull_request is not None and res_ok.pull_request.pr_number == 101
    assert git.commits == 1 and len(git.pushed) == 1 and gh.pr_calls == 1

    res_retry_pr = wf_resume.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=loaded.approval_id)
    assert res_retry_pr.status == "published"
    assert gh.pr_calls == 1


def test_25_concurrent_active_requests_and_conflicting_decisions_are_atomic(tmp_path: Path) -> None:
    sha = "a" * 40
    db_path = tmp_path / "repofixer.db"
    default_db = ApprovalSettings().db_path
    assert default_db.parent == INTERNAL_STATE_BASE
    assert not str(default_db).startswith("/private/tmp")
    assert not str(default_db).startswith("/Volumes")

    def _create(_: int):
        st = SqliteApprovalStore(db_path)
        svc = ApprovalService(store=st, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
        return svc.create_request(_payload(sha))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_create, range(4)))
    assert sum(1 for _, created in results if created) == 1
    assert len({req.approval_id for req, _ in results}) == 1
    assert (os.stat(db_path).st_mode & 0o777) == 0o600

    approval_id = results[0][0].approval_id

    def _decide(decision: str) -> str:
        st = SqliteApprovalStore(db_path)
        svc = ApprovalService(store=st, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
        from app.api.approval import ApprovalDecisionPayload
        try:
            svc.submit_decision(approval_id, f"user-{decision}", ApprovalDecisionPayload(decision=decision))  # type: ignore[arg-type]
            return f"ok:{decision}"
        except Exception:
            return f"err:{decision}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_decide, ["approved", "rejected"]))
    assert sum(1 for item in outcomes if item.startswith("ok:")) == 1
    assert sum(1 for item in outcomes if item.startswith("err:")) == 1


def test_26_remote_verification_and_ambiguous_push_recovery(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    suffix = uuid4().hex[:8]
    db_path = tmp_path / "repofixer.db"
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{suffix}"
    store = SqliteApprovalStore(db_path)
    service = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    req, _ = service.create_request(_payload(sha))
    from app.api.approval import ApprovalDecisionPayload
    service.submit_decision(req.approval_id, "alice", ApprovalDecisionPayload(decision="approved"))

    class _VerifyFlakyGitHub(_FakeGitHub):
        def __init__(self, base_sha: str) -> None:
            super().__init__(base_sha=base_sha)
            self.branch_checks = 0

        def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
            if branch != "main":
                self.branch_checks += 1
                if self.branch_checks == 2:
                    raise GitHubIntegrationError("transient timeout")
            return super().get_branch_head(owner, repo, branch, token)

    gh = _VerifyFlakyGitHub(sha)
    git = _FakePubGit(github=gh)
    wf = PublicationWorkflow(
        approval_service=service,
        store=store,
        github_client=gh,
        git_client=git,
        github_settings=GitHubSettings(publication_root=pub_root),
        token_provider={"GITHUB_TOKEN": "tok"},
    )
    first = wf.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=req.approval_id)
    assert first.status == "failed"
    assert first.publication is not None
    assert "branch_pushed" in first.publication.completed_steps
    assert "remote_verified" not in first.publication.completed_steps
    assert git.commits == 1 and len(git.pushed) == 1

    resumed = wf.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=req.approval_id)
    assert resumed.status == "published"
    assert resumed.publication is not None
    assert resumed.publication.commit_sha == "commit-sha-123"
    assert git.commits == 1 and len(git.pushed) == 1 and gh.pr_calls == 1


def test_27_github_http_client_timeout_errors_and_sha_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    client = GitHubHttpClient(GitHubSettings())
    secret = "ghp_http_secret_token_999"

    class _TimeoutResp:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): raise TimeoutError("read timed out")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _TimeoutResp())
    with pytest.raises(GitHubIntegrationError, match="timeout") as exc_t:
        client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret)
    assert secret not in str(exc_t.value)

    for code in (401, 403, 422):
        def _http_err(req, timeout=30, _code=code):
            raise urllib.error.HTTPError(req.full_url, _code, "err", {}, io.BytesIO(b""))
        monkeypatch.setattr(urllib.request, "urlopen", _http_err)
        with pytest.raises(GitHubIntegrationError, match=str(code)) as exc_h:
            client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret)
        assert secret not in str(exc_h.value)

    class _JsonResp:
        def __init__(self, obj) -> None: self._data = json.dumps(obj).encode("utf-8")
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return self._data

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _JsonResp({"not": "a list"}))
    with pytest.raises(GitHubIntegrationError, match="malformed"):
        client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret)

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _JsonResp([{"number": 5, "html_url": "https://github.com/o/r/pull/5", "head": {"sha": "other-sha"}}]))
    with pytest.raises(GitHubIntegrationError, match="different commit SHA"):
        client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret, expected_commit_sha="expected-sha")


def test_28_publication_git_symlink_unusual_filename_and_askpass_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{uuid4().hex[:8]}"
    git = SubprocessPublicationGit()

    ws1 = git.prepare_workspace(repo, pub_root, sha)
    try:
        outside = tmp_path / "outside.py"
        outside.write_text("x = 1\n", encoding="utf-8")
        target = ws1 / "src" / "calc.py"
        target.unlink()
        target.symlink_to(outside)
        with pytest.raises(PublicationError, match="symlink"):
            git.apply_and_commit(ws1, _diff(), ("src/calc.py",), "fix")
    finally:
        git.cleanup_workspace(ws1, pub_root)

    ws2 = git.prepare_workspace(repo, pub_root, sha)
    try:
        (ws2 / "unapproved with spaces.py").write_text("bad = 1\n", encoding="utf-8")
        with pytest.raises(PublicationError, match="unapproved"):
            git.apply_and_commit(ws2, _diff(), ("src/calc.py",), "fix")
    finally:
        git.cleanup_workspace(ws2, pub_root)

    ws3 = git.prepare_workspace(repo, pub_root, sha)
    try:
        git.create_branch(ws3, "repofixer/fix-42", "main", sha)
        git.apply_and_commit(ws3, _diff(), ("src/calc.py",), "fix #42")
        seen_cmds: list[list[str]] = []

        def _failing_push(cmd, **kwargs):
            seen_cmds.append(cmd)
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

        monkeypatch.setattr(subprocess, "run", _failing_push)
        with pytest.raises(GitHubIntegrationError):
            git.push_branch(ws3, "https://github.com/owner/repo", "repofixer/fix-42", "main", "ghp_secret_push_tok")
        assert seen_cmds and "--force" not in seen_cmds[0] and "--force-with-lease" not in seen_cmds[0]
        assert not list(ws3.parent.glob("askpass-*"))
    finally:
        git.cleanup_workspace(ws3, pub_root)


def _mp_create_worker(db_path_str: str, sha: str) -> tuple[str, bool]:
    db_path = Path(db_path_str)
    st = SqliteApprovalStore(db_path)
    svc = ApprovalService(store=st, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    req, created = svc.create_request(_payload(sha))
    return str(req.approval_id), created


def _mp_decide_worker(db_path_str: str, approval_id_str: str, decision: str) -> str:
    from app.api.approval import ApprovalDecisionPayload

    db_path = Path(db_path_str)
    st = SqliteApprovalStore(db_path)
    svc = ApprovalService(store=st, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    try:
        svc.submit_decision(UUID(approval_id_str), f"proc-{decision}", ApprovalDecisionPayload(decision=decision))  # type: ignore[arg-type]
        return f"ok:{decision}"
    except Exception:
        return f"err:{decision}"


def test_29_github_http_invalid_json_utf8_and_multi_pr_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    client = GitHubHttpClient(GitHubSettings())
    secret = "ghp_json_secret_123"

    class _RawResp:
        def __init__(self, data: bytes, status: int = 200) -> None:
            self._data = data
            self.status = status

        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return self._data

    for bad_bytes in (b"{not-json", b'[{"number": 1', b"\xff\xfe\xfd"):
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30, _b=bad_bytes: _RawResp(_b, 200))
        with pytest.raises(GitHubIntegrationError, match="malformed JSON") as exc:
            client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret)
        assert secret not in str(exc.value)

    pr_old = {"number": 10, "html_url": "https://github.com/o/r/pull/10", "head": {"sha": "old-sha"}}
    pr_match = {"number": 11, "html_url": "https://github.com/o/r/pull/11", "head": {"sha": "target-sha"}}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _RawResp(json.dumps([pr_old, pr_match]).encode("utf-8")))
    found = client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret, expected_commit_sha="target-sha")
    assert found is not None and found.pr_number == 11 and found.commit_sha == "target-sha"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _RawResp(json.dumps([pr_match, pr_match]).encode("utf-8")))
    with pytest.raises(GitHubIntegrationError, match="multiple matching"):
        client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret, expected_commit_sha="target-sha")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: _RawResp(json.dumps([pr_old]).encode("utf-8")))
    with pytest.raises(GitHubIntegrationError, match="different commit SHA"):
        client.find_open_pull_request("owner", "repo", "repofixer/x", "main", secret, expected_commit_sha="target-sha")


def test_30_sqlite_db_path_validation_and_companion_permissions(tmp_path: Path) -> None:
    real_db = tmp_path / "real.db"
    real_db.write_text("", encoding="utf-8")
    sym_db = tmp_path / "sym.db"
    sym_db.symlink_to(real_db)

    with pytest.raises(ValueError, match="symlink"):
        ApprovalSettings(db_path=sym_db)
    for bad_path in (Path("/private/tmp/repofixer.db"), Path("/tmp/repofixer.db"), Path("/Volumes/Untitled/repofixer.db")):
        with pytest.raises(ValueError):
            ApprovalSettings(db_path=bad_path)

    db_dir = tmp_path / "secured"
    db_path = db_dir / "repofixer.db"
    store = SqliteApprovalStore(db_path)
    svc = ApprovalService(store=store, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    svc.create_request(_payload("b" * 40))

    assert (os.stat(db_dir).st_mode & 0o777) == 0o700
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            assert (os.stat(candidate).st_mode & 0o777) == 0o600


def test_31_ambiguous_push_timeout_and_new_instance_resume(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    suffix = uuid4().hex[:8]
    db_path = tmp_path / "state.db"
    pub_root = INTERNAL_PUBLICATION_BASE / f"test-{suffix}"

    store1 = SqliteApprovalStore(db_path)
    svc1 = ApprovalService(store=store1, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    req, _ = svc1.create_request(_payload(sha))
    from app.api.approval import ApprovalDecisionPayload
    svc1.submit_decision(req.approval_id, "alice", ApprovalDecisionPayload(decision="approved"))

    gh = _FakeGitHub(base_sha=sha)

    class _AmbiguousTimeoutPushGit(_FakePubGit):
        def push_branch(self, workspace: Path, canonical_remote_url: str, branch_name: str, base_branch: str, token: str) -> None:
            self.pushed.append(branch_name)
            gh.remote_branches[branch_name] = "commit-sha-123"
            raise GitHubIntegrationError("push timed out after remote updated")

    git1 = _AmbiguousTimeoutPushGit(github=gh)
    wf1 = PublicationWorkflow(approval_service=svc1, store=store1, github_client=gh, git_client=git1, github_settings=GitHubSettings(publication_root=pub_root), token_provider={"GITHUB_TOKEN": "tok"})
    res_ambig = wf1.run(source_workspace=repo, execution_report=_report(sha), repository_id="owner/repo", current_unified_diff=_diff(), approval_id=req.approval_id)
    assert res_ambig.status == "published"
    assert git1.commits == 1 and len(git1.pushed) == 1 and gh.pr_calls == 1

    # Part 2: fail at verify_remote, then resume with a brand-new workflow + store instance
    req2, _ = svc1.create_request(_payload(sha, _diff("    return a + b + 3")))
    svc1.submit_decision(req2.approval_id, "alice", ApprovalDecisionPayload(decision="approved"))

    class _FlakyVerifyGitHub(_FakeGitHub):
        def __init__(self, base_sha: str) -> None:
            super().__init__(base_sha=base_sha)
            self.fail_next_non_main = True

        def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
            if branch != "main" and branch in self.remote_branches and self.fail_next_non_main:
                self.fail_next_non_main = False
                raise GitHubIntegrationError("transient verify timeout")
            return super().get_branch_head(owner, repo, branch, token)

    gh2 = _FlakyVerifyGitHub(sha)
    git2 = _FakePubGit(github=gh2)
    wf2 = PublicationWorkflow(approval_service=svc1, store=store1, github_client=gh2, git_client=git2, github_settings=GitHubSettings(publication_root=pub_root), token_provider={"GITHUB_TOKEN": "tok"})
    interrupted = wf2.run(source_workspace=repo, execution_report=_report(sha, _diff("    return a + b + 3")), repository_id="owner/repo", current_unified_diff=_diff("    return a + b + 3"), approval_id=req2.approval_id)
    assert interrupted.status == "failed"
    assert interrupted.publication is not None
    assert "branch_pushed" in interrupted.publication.completed_steps
    assert "remote_verified" not in interrupted.publication.completed_steps

    store_reloaded = SqliteApprovalStore(db_path)
    svc_reloaded = ApprovalService(store=store_reloaded, settings=ApprovalSettings(db_path=db_path), clock=_FakeClock())
    wf_reloaded = PublicationWorkflow(approval_service=svc_reloaded, store=store_reloaded, github_client=gh2, git_client=git2, github_settings=GitHubSettings(publication_root=pub_root), token_provider={"GITHUB_TOKEN": "tok"})
    resumed = wf_reloaded.run(source_workspace=repo, execution_report=_report(sha, _diff("    return a + b + 3")), repository_id="owner/repo", current_unified_diff=_diff("    return a + b + 3"), approval_id=req2.approval_id)
    assert resumed.status == "published"
    assert resumed.publication is not None and resumed.publication.commit_sha == "commit-sha-123"
    assert git2.commits == 1 and len(git2.pushed) == 1 and gh2.pr_calls == 1


def test_32_multiprocess_sqlite_concurrency_and_final_state(tmp_path: Path) -> None:
    db_path = tmp_path / "mp.db"
    sha = "c" * 40
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        created_results = pool.starmap(_mp_create_worker, [(str(db_path), sha) for _ in range(4)])

    assert sum(1 for _, created in created_results if created) == 1
    assert len({aid for aid, _ in created_results}) == 1
    approval_id_str = created_results[0][0]

    with ctx.Pool(processes=2) as pool:
        decision_results = pool.starmap(
            _mp_decide_worker,
            [(str(db_path), approval_id_str, "approved"), (str(db_path), approval_id_str, "rejected")],
        )

    winners = [item.split(":", 1)[1] for item in decision_results if item.startswith("ok:")]
    losers = [item.split(":", 1)[1] for item in decision_results if item.startswith("err:")]
    assert len(winners) == 1 and len(losers) == 1

    final_store = SqliteApprovalStore(db_path)
    persisted = final_store.get_approval(UUID(approval_id_str))
    assert persisted is not None
    assert persisted.status == winners[0]


def test_33_subprocess_publication_git_allows_new_files_in_untracked_subdir(tmp_path: Path) -> None:
    from app.core.config import INTERNAL_PUBLICATION_BASE
    from app.integrations.github import SubprocessPublicationGit

    origin = tmp_path / "origin"
    origin.mkdir()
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
    subprocess.run(["git", "init", str(origin)], check=True, capture_output=True, env=env)
    (origin / "README.md").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(origin), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    base_sha = subprocess.run(
        ["git", "-C", str(origin), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, env=env
    ).stdout.strip()

    pub_root = INTERNAL_PUBLICATION_BASE / f"test-pub-{uuid4().hex[:8]}"
    pub_git = SubprocessPublicationGit()
    ws = pub_git.prepare_workspace(origin, pub_root, base_sha)
    try:
        pub_git.create_branch(ws, "repofixer/issue-1-greeting-function", "main", base_sha)
        diff = (
            "diff --git a/greetings.py b/greetings.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/greetings.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def greet(name):\n"
            "+    return f'Hello, {name}!' if name else 'Hello, World!'\n"
            "diff --git a/tests/test_greetings.py b/tests/test_greetings.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/tests/test_greetings.py\n"
            "@@ -0,0 +1,3 @@\n"
            "+import pytest\n"
            "+def test_greet():\n"
            "+    assert True\n"
        )
        commit_sha = pub_git.apply_and_commit(
            ws,
            diff,
            ("greetings.py", "tests/test_greetings.py"),
            "Add greetings module",
        )
        assert len(commit_sha) == 40
        committed_files = subprocess.check_output(
            ["git", "-C", str(ws), "diff-tree", "--no-commit-id", "--name-only", "-r", commit_sha],
            text=True,
            env=env,
        ).splitlines()
        assert sorted(committed_files) == ["greetings.py", "tests/test_greetings.py"]
    finally:
        pub_git.cleanup_workspace(ws, pub_root)
        if pub_root.exists():
            pub_root.rmdir()


def test_git_subprocess_error_surfaces_403_permission_and_redacts_tokens() -> None:
    from app.integrations.github import _format_git_subprocess_error

    err_403 = subprocess.CalledProcessError(
        returncode=128,
        cmd=["git", "push"],
        stderr=(
            "remote: Write access to repository not granted.\n"
            "fatal: unable to access 'https://x-access-token:ghs_secret123456789@github.com/o/r.git/': "
            "The requested URL returned error: 403"
        ),
    )
    msg_403 = _format_git_subprocess_error(err_403)
    assert "HTTP 403" in msg_403
    assert "Contents: Read and write" in msg_403
    assert "ghs_secret123456789" not in msg_403

    err_generic = subprocess.CalledProcessError(
        returncode=1,
        cmd=["git", "push"],
        stderr="fatal: remote error with ghs_secret123456789 token",
    )
    msg_gen = _format_git_subprocess_error(err_generic)
    assert msg_gen.startswith("Git publication operation failed:")
    assert "ghs_secret123456789" not in msg_gen
    assert "[REDACTED]" in msg_gen
