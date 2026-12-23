"""LangGraph human-approval and idempotent GitHub PR publication workflow."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph  # type: ignore[import-not-found]
from pydantic import BaseModel, ConfigDict

from app.api.approval import ApprovalService, CreateApprovalRequestPayload
from app.core.config import AuthSessionSettings, GitHubSettings
from app.core.errors import ApprovalError, GitHubIntegrationError, PublicationError
from app.execution.models import FinalExecutionReport
from app.integrations.github import (
    GitHubClient,
    GitHubHttpClient,
    PublicationGitClient,
    SubprocessPublicationGit,
    parse_github_owner_repo,
)
from app.integrations.github_app import GitHubCredentialError, GitHubCredentialProvider
from app.models.approval import (
    ApprovalRequest,
    ApprovalStore,
    PublicationState,
    PublicationStep,
    PullRequestRecord,
    utc_now,
)

PublicationOutcomeStatus = Literal[
    "pending_approval",
    "rejected",
    "changes_requested",
    "expired",
    "stale",
    "published",
    "failed",
    "blocked",
]


class PublicationResult(BaseModel):
    """Structured final result of the Milestone 5 approval and publication workflow."""

    model_config = ConfigDict(frozen=True)

    status: PublicationOutcomeStatus
    approval: ApprovalRequest
    publication: PublicationState | None = None
    pull_request: PullRequestRecord | None = None
    failure_reason: str | None = None


class PublicationGraphState(TypedDict, total=False):
    approval_id: UUID | None
    create_payload: CreateApprovalRequestPayload | None
    source_workspace: Path
    execution_report: FinalExecutionReport
    current_unified_diff: str
    repository_id: str
    owner_user_id: str | None
    approval: ApprovalRequest
    publication: PublicationState
    owner: str
    repo: str
    token: str
    pub_workspace: Path | None
    outcome_status: PublicationOutcomeStatus
    failure_reason: str | None
    result: PublicationResult


def _deterministic_branch_name(issue_reference: str, patch_sha256: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", issue_reference.strip()).strip("-._") or "issue"
    return f"repofixer/{slug[:40]}-{patch_sha256[:8]}"


class PublicationWorkflow:
    """Recoverable LangGraph workflow for approval gating and GitHub PR publication."""

    def __init__(
        self,
        *,
        approval_service: ApprovalService,
        store: ApprovalStore,
        github_client: GitHubClient | None = None,
        git_client: PublicationGitClient | None = None,
        github_settings: GitHubSettings | None = None,
        token_provider: os._Environ[str] | dict[str, str] | None = None,
        credential_provider: GitHubCredentialProvider | None = None,
    ) -> None:
        self._approval_service = approval_service
        self._store = store
        self._settings = github_settings or GitHubSettings()
        self._github = github_client or GitHubHttpClient(self._settings)
        self._git = git_client or SubprocessPublicationGit()
        self._env = token_provider
        self._credential_provider = credential_provider

        graph = StateGraph(PublicationGraphState)
        graph.add_node("prepare_approval", self._prepare_approval)
        graph.add_node("validate_approval", self._validate_approval)
        graph.add_node("prepare_workspace", self._prepare_workspace)
        graph.add_node("create_branch", self._create_branch)
        graph.add_node("apply_and_commit", self._apply_and_commit)
        graph.add_node("push_branch", self._push_branch)
        graph.add_node("verify_remote", self._verify_remote)
        graph.add_node("create_or_retrieve_pr", self._create_or_retrieve_pr)
        graph.add_node("finalize", self._finalize)

        graph.add_edge(START, "prepare_approval")
        graph.add_conditional_edges(
            "prepare_approval",
            self._route_if_ready,
            {"continue": "validate_approval", "stop": "finalize"},
        )
        graph.add_conditional_edges(
            "validate_approval",
            self._route_after_validation,
            {
                "publish": "prepare_workspace",
                "verify_only": "verify_remote",
                "pr_only": "create_or_retrieve_pr",
                "stop": "finalize",
            },
        )
        graph.add_conditional_edges(
            "prepare_workspace",
            self._route_if_ready,
            {"continue": "create_branch", "stop": "finalize"},
        )
        graph.add_conditional_edges(
            "create_branch",
            self._route_if_ready,
            {"continue": "apply_and_commit", "stop": "finalize"},
        )
        graph.add_conditional_edges(
            "apply_and_commit",
            self._route_if_ready,
            {"continue": "push_branch", "stop": "finalize"},
        )
        graph.add_conditional_edges(
            "push_branch",
            self._route_if_ready,
            {"continue": "verify_remote", "stop": "finalize"},
        )
        graph.add_conditional_edges(
            "verify_remote",
            self._route_if_ready,
            {"continue": "create_or_retrieve_pr", "stop": "finalize"},
        )
        graph.add_edge("create_or_retrieve_pr", "finalize")
        graph.add_edge("finalize", END)
        self._graph = graph.compile()

    def run(
        self,
        *,
        source_workspace: Path,
        execution_report: FinalExecutionReport,
        repository_id: str,
        current_unified_diff: str,
        approval_id: UUID | None = None,
        create_payload: CreateApprovalRequestPayload | None = None,
        owner_user_id: str | None = None,
    ) -> PublicationResult:
        initial: PublicationGraphState = {
            "approval_id": approval_id,
            "create_payload": create_payload,
            "source_workspace": source_workspace,
            "execution_report": execution_report,
            "repository_id": repository_id,
            "owner_user_id": owner_user_id,
            "current_unified_diff": current_unified_diff,
            "pub_workspace": None,
        }
        final_state = self._graph.invoke(initial)
        return final_state["result"]

    def _prepare_approval(self, state: PublicationGraphState) -> PublicationGraphState:
        approval_id = state.get("approval_id")
        if approval_id is not None:
            req = self._approval_service.get_request(approval_id)
        else:
            payload = state.get("create_payload")
            if payload is None:
                raise ApprovalError("approval_id or create_payload is required")
            req, _ = self._approval_service.create_request(payload)

        pub = self._store.get_publication(req.approval_id)
        if pub is None:
            pub = PublicationState(approval_id=req.approval_id, updated_at=utc_now())
            self._store.save_publication(pub)

        if req.status == "pending":
            return {"approval": req, "publication": pub, "outcome_status": "pending_approval"}
        if req.status == "rejected":
            return {"approval": req, "publication": pub, "outcome_status": "rejected", "failure_reason": "approval was rejected"}
        if req.status == "changes_requested":
            return {"approval": req, "publication": pub, "outcome_status": "changes_requested", "failure_reason": "changes were requested"}
        if req.status == "expired":
            return {"approval": req, "publication": pub, "outcome_status": "expired", "failure_reason": "approval expired"}
        if req.status == "stale":
            return {"approval": req, "publication": pub, "outcome_status": "stale", "failure_reason": req.stale_reason or "approval is stale"}

        return {"approval": req, "publication": pub}

    def _validate_approval(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]

        if req.status == "completed" and pub.pull_request is not None:
            return {"outcome_status": "published"}

        token = ""
        if self._credential_provider is not None:
            try:
                resolved = self._credential_provider.get_token_for_repository(
                    state.get("owner_user_id"),
                    req.canonical_repository_url,
                    required=True,
                )
                token = (resolved or "").strip()
            except GitHubCredentialError as error:
                return self._fail(pub, "blocked", str(error))
        elif self._env is not None:
            token = self._env.get(self._settings.token_env_var, "").strip()
        else:
            auth_cfg = AuthSessionSettings()
            if not auth_cfg.is_production and auth_cfg.allow_global_github_token_fallback:
                token = os.environ.get(self._settings.token_env_var, "").strip()
        if not token:
            return self._fail(pub, "blocked", f"missing {self._settings.token_env_var} or GitHub App installation token")

        try:
            owner, repo = parse_github_owner_repo(req.canonical_repository_url)
        except Exception as error:
            return self._fail(pub, "failed", str(error))

        try:
            remote_base_sha = self._github.get_branch_head(owner, repo, req.base_branch, token)
        except GitHubIntegrationError as error:
            return self._fail(pub, "failed", str(error))

        if remote_base_sha is None:
            return self._fail(pub, "failed", f"base branch '{req.base_branch}' not found on remote")

        try:
            verified = self._approval_service.verify_for_publication(
                req.approval_id,
                current_unified_diff=state["current_unified_diff"],
                current_base_commit_sha=remote_base_sha,
                repository_id=state["repository_id"],
            )
        except ApprovalError as error:
            refreshed = self._approval_service.get_request(req.approval_id)
            outcome: PublicationOutcomeStatus = (
                "stale" if refreshed.status == "stale" else ("expired" if refreshed.status == "expired" else "failed")
            )
            return {
                "approval": refreshed,
                **self._fail(pub, outcome, str(error)),
            }

        pub = self._record_step(pub, "approval_verified", status="in_progress")
        return {"approval": verified, "publication": pub, "owner": owner, "repo": repo, "token": token}

    def _prepare_workspace(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]
        try:
            ws = self._git.prepare_workspace(
                state["source_workspace"],
                self._settings.publication_root,
                req.base_commit_sha,
            )
            return {"pub_workspace": ws}
        except (PublicationError, GitHubIntegrationError) as error:
            return self._fail(pub, "failed", str(error))

    def _create_branch(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]
        ws = state["pub_workspace"]
        assert ws is not None

        branch_name = pub.branch_name or _deterministic_branch_name(req.issue_reference, req.patch_sha256)
        if branch_name == req.base_branch:
            return self._fail(pub, "failed", "refusing to use base branch as feature branch")

        if "branch_created" in pub.completed_steps and pub.branch_name:
            try:
                self._git.create_branch(ws, pub.branch_name, req.base_branch, req.base_commit_sha)
            except (PublicationError, GitHubIntegrationError) as error:
                return self._fail(pub, "failed", str(error))
            return {}

        try:
            existing_remote = self._github.get_branch_head(state["owner"], state["repo"], branch_name, state["token"])
        except GitHubIntegrationError as error:
            return self._fail(pub, "failed", str(error))
        if existing_remote is not None:
            return self._fail(pub, "failed", f"remote branch '{branch_name}' already exists; refusing to overwrite")

        try:
            self._git.create_branch(ws, branch_name, req.base_branch, req.base_commit_sha)
        except (PublicationError, GitHubIntegrationError) as error:
            return self._fail(pub, "failed", str(error))

        pub = self._record_step(pub, "branch_created", branch_name=branch_name)
        return {"publication": pub}

    def _apply_and_commit(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]
        ws = state["pub_workspace"]
        assert ws is not None

        message = f"Fix {req.issue_reference}: {req.patch_summary[:72]}"
        try:
            commit_sha = self._git.apply_and_commit(ws, req.unified_diff, req.allowed_paths, message)
        except (PublicationError, GitHubIntegrationError) as error:
            return self._fail(pub, "failed", str(error))

        pub = self._record_step(pub, "patch_applied")
        pub = self._record_step(pub, "commit_created", commit_sha=commit_sha)
        return {"publication": pub}

    def _push_branch(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]
        ws = state["pub_workspace"]
        assert ws is not None and pub.branch_name is not None

        if "branch_pushed" in pub.completed_steps:
            return {}

        try:
            self._git.push_branch(
                ws,
                req.canonical_repository_url,
                pub.branch_name,
                req.base_branch,
                state["token"],
            )
        except (PublicationError, GitHubIntegrationError) as error:
            try:
                remote_sha = self._github.get_branch_head(
                    state["owner"],
                    state["repo"],
                    pub.branch_name,
                    state["token"],
                )
            except GitHubIntegrationError:
                remote_sha = None
            if remote_sha is not None and pub.commit_sha is not None and remote_sha == pub.commit_sha:
                pub = self._record_step(pub, "branch_pushed")
                return {"publication": pub}
            return self._fail(pub, "failed", str(error))

        pub = self._record_step(pub, "branch_pushed")
        return {"publication": pub}

    def _verify_remote(self, state: PublicationGraphState) -> PublicationGraphState:
        pub = state["publication"]
        assert pub.branch_name is not None

        if "remote_verified" in pub.completed_steps and pub.remote_sha:
            return {}

        try:
            remote_sha = self._github.get_branch_head(
                state["owner"],
                state["repo"],
                pub.branch_name,
                state["token"],
            )
        except GitHubIntegrationError as error:
            return self._fail(pub, "failed", str(error))

        if remote_sha is None or (pub.commit_sha is not None and remote_sha != pub.commit_sha):
            return self._fail(pub, "failed", "remote branch SHA verification failed after push")

        pub = self._record_step(pub, "remote_verified", remote_sha=remote_sha)
        return {"publication": pub}

    def _create_or_retrieve_pr(self, state: PublicationGraphState) -> PublicationGraphState:
        req = state["approval"]
        pub = state["publication"]
        if "remote_verified" not in pub.completed_steps or not pub.branch_name:
            return self._fail(pub, "failed", "refusing to create PR before remote branch push is verified")

        try:
            existing = self._github.find_open_pull_request(
                state["owner"],
                state["repo"],
                pub.branch_name,
                req.base_branch,
                state["token"],
                expected_commit_sha=pub.remote_sha or pub.commit_sha,
            )
            if existing is not None:
                pr = existing
            else:
                body = self._build_pr_body(req, state["execution_report"])
                pr = self._github.create_pull_request(
                    state["owner"],
                    state["repo"],
                    title=f"RepoFixer: {req.issue_reference} - {req.patch_summary[:60]}",
                    body=body,
                    head_branch=pub.branch_name,
                    base_branch=req.base_branch,
                    commit_sha=pub.remote_sha or pub.commit_sha or req.base_commit_sha,
                    token=state["token"],
                )
        except GitHubIntegrationError as error:
            return self._fail(pub, "failed", str(error))

        pub = self._record_step(pub, "pull_request_created", status="completed", pull_request=pr)
        completed_req = self._approval_service.mark_completed(req.approval_id)
        return {"approval": completed_req, "publication": pub, "outcome_status": "published"}

    def _finalize(self, state: PublicationGraphState) -> PublicationGraphState:
        ws = state.get("pub_workspace")
        if ws is not None:
            try:
                self._git.cleanup_workspace(ws, self._settings.publication_root)
            except Exception:
                pass
        pub = state.get("publication")
        outcome = state.get("outcome_status", "failed")
        return {
            "pub_workspace": None,
            "result": PublicationResult(
                status=outcome,
                approval=state["approval"],
                publication=pub,
                pull_request=pub.pull_request if pub else None,
                failure_reason=state.get("failure_reason"),
            ),
        }

    def _record_step(
        self,
        pub: PublicationState,
        step: PublicationStep,
        *,
        status: Literal["not_started", "in_progress", "completed", "failed", "blocked"] | None = None,
        branch_name: str | None = None,
        commit_sha: str | None = None,
        remote_sha: str | None = None,
        pull_request: PullRequestRecord | None = None,
    ) -> PublicationState:
        steps = pub.completed_steps if step in pub.completed_steps else (*pub.completed_steps, step)
        updated = pub.model_copy(
            update={
                "status": status or pub.status,
                "completed_steps": steps,
                "branch_name": branch_name if branch_name is not None else pub.branch_name,
                "commit_sha": commit_sha if commit_sha is not None else pub.commit_sha,
                "remote_sha": remote_sha if remote_sha is not None else pub.remote_sha,
                "pull_request": pull_request if pull_request is not None else pub.pull_request,
                "failure_reason": None,
                "updated_at": utc_now(),
            }
        )
        self._store.save_publication(updated)
        return updated

    def _fail(
        self,
        pub: PublicationState,
        outcome: PublicationOutcomeStatus,
        reason: str,
    ) -> PublicationGraphState:
        pub_status: Literal["failed", "blocked"] = "blocked" if outcome == "blocked" else "failed"
        updated = pub.model_copy(
            update={"status": pub_status, "failure_reason": reason, "updated_at": utc_now()}
        )
        self._store.save_publication(updated)
        return {"publication": updated, "outcome_status": outcome, "failure_reason": reason}

    @staticmethod
    def _route_if_ready(state: PublicationGraphState) -> str:
        return "stop" if state.get("outcome_status") is not None else "continue"

    @staticmethod
    def _route_after_validation(state: PublicationGraphState) -> str:
        if state.get("outcome_status") is not None:
            return "stop"
        pub = state["publication"]
        if "branch_pushed" in pub.completed_steps and "remote_verified" in pub.completed_steps:
            return "pr_only"
        if "branch_pushed" in pub.completed_steps:
            return "verify_only"
        return "publish"

    @staticmethod
    def _build_pr_body(req: ApprovalRequest, report: FinalExecutionReport) -> str:
        files_md = "\n".join(f"- `{path}`" for path in req.changed_files)
        return (
            f"## Problem Summary\n{req.issue_reference}\n\n"
            f"## Proposed Solution\n{req.patch_summary}\n\n"
            f"## Files Changed\n{files_md}\n\n"
            f"## Test Results (Milestone 4)\n"
            f"- Status: `{report.execution_status}` (`{req.test_execution_summary}`)\n"
            f"- Base commit: `{req.base_commit_sha}`\n"
            f"- Patch SHA-256: `{req.patch_sha256}`\n\n"
            f"## Limitations\n"
            f"Automated validation ran in an isolated offline container; verify full CI checks before merging.\n\n"
            f"---\n*Generated with RepoFixer after explicit human approval (`{req.approval_id}`).*"
        )
