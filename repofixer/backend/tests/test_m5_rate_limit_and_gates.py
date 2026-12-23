"""Focused tests for M5 rate-limit handling, approval gates, and token redaction."""

from __future__ import annotations

from email.message import Message
import io
from pathlib import Path
import urllib.error
from uuid import uuid4

import pytest

from app.agents.models import CandidatePatch
from app.api.approval import ApprovalService, CreateApprovalRequestPayload
from app.core.config import ApprovalSettings, GitHubSettings
from app.core.errors import ApprovalError, GitHubIntegrationError
from app.execution.models import DockerExecutionConfig, FinalExecutionReport
from app.integrations.github import GitHubHttpClient
from app.models.approval import SqliteApprovalStore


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


def test_1_github_http_client_handles_rate_limit_429_and_403_without_leaking_token(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_token = "ghp_super_secret_rate_limit_token_12345"
    client = GitHubHttpClient(GitHubSettings(api_base_url="https://api.github.com"))

    def _raise_429(*args, **kwargs):
        raise _http_error(429, headers={"Retry-After": "60"})

    monkeypatch.setattr("urllib.request.urlopen", _raise_429)
    with pytest.raises(GitHubIntegrationError) as exc_429:
        client.get_branch_head("owner", "repo", "main", secret_token)
    assert "rate limit exceeded (HTTP 429)" in str(exc_429.value)
    assert "retry after 60s" in str(exc_429.value)
    assert secret_token not in str(exc_429.value)

    def _raise_403_ratelimit(*args, **kwargs):
        raise _http_error(403, headers={"X-RateLimit-Remaining": "0", "Retry-After": "120"})

    monkeypatch.setattr("urllib.request.urlopen", _raise_403_ratelimit)
    with pytest.raises(GitHubIntegrationError) as exc_403:
        client.get_branch_head("owner", "repo", "main", secret_token)
    assert "rate limit exceeded (HTTP 403)" in str(exc_403.value)
    assert "retry after 120s" in str(exc_403.value)
    assert secret_token not in str(exc_403.value)


def test_2_approval_service_blocks_failed_m4_execution_report(tmp_path: Path) -> None:
    store = SqliteApprovalStore(tmp_path / "approval.db")
    service = ApprovalService(store=store, settings=ApprovalSettings(db_path=tmp_path / "approval.db"))
    failed_report = FinalExecutionReport(
        repository_id="repo-1",
        expected_commit_sha="a" * 40,
        patch_id="p1",
        attempt=1,
        patch_application_status="applied",
        test_command_id="pytest",
        test_exit_code=1,
        execution_status="failed",
        duration_seconds=0.5,
        resource_limits=DockerExecutionConfig(),
        cleanup_status="cleaned",
        failure_category="test_failure",
        final_status="failed",
        final_patch=CandidatePatch(
            unified_diff=(
                "diff --git a/app.py b/app.py\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1 +1 @@\n"
                "-x = 1\n"
                "+x = 2\n"
            ),
            rationale="change x",
        ),
    )
    payload = CreateApprovalRequestPayload(
        canonical_repository_url="https://github.com/owner/repo.git",
        issue_reference="issue-1",
        base_branch="main",
        allowed_paths=("app.py",),
        patch_summary="change x",
        execution_report_id=str(uuid4()),
        execution_report=failed_report,
    )
    with pytest.raises(ApprovalError, match="unsuccessful execution report"):
        service.create_request(payload)


def test_3_concurrent_claim_publication_allows_single_claimant(tmp_path: Path) -> None:
    store = SqliteApprovalStore(tmp_path / "pub.db")
    service = ApprovalService(store=store, settings=ApprovalSettings(db_path=tmp_path / "pub.db"))
    passing_report = FinalExecutionReport(
        repository_id="repo-1",
        expected_commit_sha="a" * 40,
        patch_id="p1",
        attempt=1,
        patch_application_status="applied",
        test_command_id="pytest",
        test_exit_code=0,
        execution_status="passed",
        duration_seconds=0.5,
        resource_limits=DockerExecutionConfig(),
        cleanup_status="cleaned",
        failure_category="none",
        final_status="success",
        final_patch=CandidatePatch(
            unified_diff=(
                "diff --git a/app.py b/app.py\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1 +1 @@\n"
                "-x = 1\n"
                "+x = 2\n"
            ),
            rationale="change x",
        ),
    )
    req, _ = service.create_request(
        CreateApprovalRequestPayload(
            canonical_repository_url="https://github.com/owner/repo.git",
            issue_reference="issue-1",
            base_branch="main",
            allowed_paths=("app.py",),
            patch_summary="change x",
            execution_report_id=str(uuid4()),
            execution_report=passing_report,
        )
    )
    s1, claimed1 = store.claim_publication(req.approval_id)
    s2, claimed2 = store.claim_publication(req.approval_id)
    assert claimed1 is True
    assert s1.status == "in_progress"
    assert claimed2 is False
    assert s2.status == "in_progress"
