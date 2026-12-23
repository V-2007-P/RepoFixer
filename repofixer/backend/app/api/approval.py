"""Authenticated human-approval service and Pydantic API boundary."""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta
from typing import Callable, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.agents.patch_validator import is_approved_new_source_path, is_approved_new_test_path, normalize_patch_path, validate_patch
from app.core.config import ApprovalSettings
from app.core.errors import ApprovalAuthError, ApprovalError
from app.execution.models import FinalExecutionReport
from app.models.approval import (
    ApprovalDecisionRecord,
    ApprovalRequest,
    ApprovalStore,
    SqliteApprovalStore,
    compute_patch_sha256,
    utc_now,
)


class AuthenticatedActor(BaseModel):
    """Verified operator identity returned by Authenticator."""

    model_config = ConfigDict(frozen=True)

    actor_id: str = Field(min_length=1)
    role: Literal["reviewer", "admin"]


class Authenticator(Protocol):
    """Authentication and authorization boundary for approval endpoints."""

    def authenticate(self, token: str | None) -> AuthenticatedActor:
        """Verify caller token and return authorized actor or raise ApprovalAuthError."""


class TokenAuthenticator:
    """Constant-time token authenticator mapping operator tokens to reviewer identities."""

    def __init__(self, valid_tokens: dict[str, AuthenticatedActor]) -> None:
        if not valid_tokens:
            raise ValueError("at least one operator token must be configured")
        self._tokens = dict(valid_tokens)

    def authenticate(self, token: str | None) -> AuthenticatedActor:
        if not token or not token.strip():
            raise ApprovalAuthError("authentication token is required")
        presented = token.strip()
        for configured, actor in self._tokens.items():
            if hmac.compare_digest(presented, configured):
                return actor
        raise ApprovalAuthError("invalid or unauthorized authentication token")


class CreateApprovalRequestPayload(BaseModel):
    """API input to create a reviewable approval request from an execution report."""

    model_config = ConfigDict(frozen=True)

    canonical_repository_url: str = Field(min_length=1)
    issue_reference: str = Field(min_length=1, max_length=200)
    base_branch: str = Field(min_length=1, max_length=200)
    allowed_paths: tuple[str, ...] = Field(min_length=1)
    patch_summary: str = Field(min_length=1, max_length=4000)
    execution_report_id: str = Field(min_length=1)
    execution_report: FinalExecutionReport


class ApprovalDecisionPayload(BaseModel):
    """API input for an explicit human approval decision."""

    model_config = ConfigDict(frozen=True)

    decision: Literal["approved", "rejected", "changes_requested"]
    comment: str = Field(default="", max_length=2000)


class ApprovalResponse(BaseModel):
    """API output representing an approval request and whether it was newly created."""

    model_config = ConfigDict(frozen=True)

    request: ApprovalRequest
    created: bool = False


class ApprovalHistoryResponse(BaseModel):
    """API output listing stored approval requests."""

    model_config = ConfigDict(frozen=True)

    items: tuple[ApprovalRequest, ...]


class ApprovalService:
    """Manages durable, hash-bound, commit-bound human approval lifecycles."""

    def __init__(
        self,
        store: ApprovalStore | None = None,
        settings: ApprovalSettings | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._settings = settings or ApprovalSettings()
        self._store = store or SqliteApprovalStore(self._settings.db_path)
        self._clock = clock

    def create_request(self, payload: CreateApprovalRequestPayload) -> tuple[ApprovalRequest, bool]:
        report = payload.execution_report
        if (
            report.final_status != "success"
            or report.patch_application_status != "applied"
            or report.execution_status != "passed"
            or report.final_patch is None
        ):
            raise ApprovalError("cannot create approval request from an unsuccessful execution report")

        norm_allowed = {normalize_patch_path(p) for p in payload.allowed_paths}
        validation = validate_patch(
            report.final_patch.unified_diff,
            set(payload.allowed_paths),
            allowed_new_test_paths={p for p in norm_allowed if is_approved_new_test_path(p)},
            allowed_new_source_paths={p for p in norm_allowed if is_approved_new_source_path(p)},
        )
        if not validation.valid:
            raise ApprovalError(f"candidate patch failed validation: {'; '.join(validation.errors)}")

        now = self._clock()
        patch_sha = compute_patch_sha256(report.final_patch.unified_diff)
        test_summary = (
            f"command={report.test_command_id or 'unknown'} "
            f"exit_code={report.test_exit_code} "
            f"attempts={report.attempt} "
            f"duration={report.duration_seconds}s"
        )
        candidate = ApprovalRequest(
            approval_id=uuid4(),
            repository_id=report.repository_id,
            canonical_repository_url=payload.canonical_repository_url,
            issue_reference=payload.issue_reference,
            base_branch=payload.base_branch,
            base_commit_sha=report.expected_commit_sha,
            patch_id=report.patch_id,
            patch_sha256=patch_sha,
            unified_diff=report.final_patch.unified_diff,
            allowed_paths=payload.allowed_paths,
            changed_files=validation.changed_paths,
            patch_summary=payload.patch_summary,
            test_execution_summary=test_summary,
            execution_report_id=payload.execution_report_id,
            created_at=now,
            expires_at=now + timedelta(seconds=self._settings.approval_ttl_seconds),
            status="pending",
        )
        stored, created = self._store.create_or_get_active(candidate)
        if not created:
            refreshed = self._expire_if_needed(stored)
            if refreshed.status == "expired":
                return self._store.create_or_get_active(candidate)
            return refreshed, False
        return stored, True

    def get_request(self, approval_id: UUID) -> ApprovalRequest:
        req = self._store.get_approval(approval_id)
        if req is None:
            raise ApprovalError("approval request not found")
        return self._expire_if_needed(req)

    def submit_decision(
        self,
        approval_id: UUID,
        actor: str,
        payload: ApprovalDecisionPayload,
    ) -> ApprovalRequest:
        req = self.get_request(approval_id)
        if req.status in {"expired", "stale", "completed"}:
            raise ApprovalError(f"cannot decide approval in '{req.status}' state")
        if req.status in {"approved", "rejected", "changes_requested"}:
            if req.decision is not None and req.decision.decision == payload.decision:
                return req
            raise ApprovalError(f"approval request already finalized as '{req.status}'")

        now = self._clock()
        candidate = req.model_copy(
            update={
                "status": payload.decision,
                "decision": ApprovalDecisionRecord(
                    decision=payload.decision,
                    actor=actor,
                    comment=payload.comment,
                    decided_at=now,
                ),
            }
        )
        stored, transitioned = self._store.decide_pending(approval_id, candidate)
        if transitioned:
            return stored
        if stored.decision is not None and stored.decision.decision == payload.decision:
            return stored
        raise ApprovalError(f"approval request already finalized as '{stored.status}'")

    def mark_stale(self, approval_id: UUID, reason: str) -> ApprovalRequest:
        req = self.get_request(approval_id)
        if req.status == "completed":
            return req
        updated = req.model_copy(update={"status": "stale", "stale_reason": reason})
        self._store.save_approval(updated)
        return updated

    def mark_completed(self, approval_id: UUID) -> ApprovalRequest:
        req = self.get_request(approval_id)
        updated = req.model_copy(update={"status": "completed"})
        self._store.save_approval(updated)
        return updated

    def verify_for_publication(
        self,
        approval_id: UUID,
        *,
        current_unified_diff: str,
        current_base_commit_sha: str,
        repository_id: str,
    ) -> ApprovalRequest:
        req = self.get_request(approval_id)
        if req.repository_id != repository_id:
            raise ApprovalError("repository identity does not match approved request")
        if req.status == "pending":
            raise ApprovalError("approval is still pending explicit human decision")
        if req.status in {"rejected", "changes_requested", "expired", "stale"}:
            raise ApprovalError(f"approval is '{req.status}' and cannot be published")
        if compute_patch_sha256(current_unified_diff) != req.patch_sha256:
            self.mark_stale(approval_id, "candidate patch hash changed after approval")
            raise ApprovalError("candidate patch hash changed after approval; re-approval required")
        if current_base_commit_sha != req.base_commit_sha:
            self.mark_stale(approval_id, "base branch commit changed after approval")
            raise ApprovalError("base commit changed after approval; revalidation and new approval required")
        return req

    def list_history(self, repository_id: str | None = None) -> tuple[ApprovalRequest, ...]:
        items = self._store.list_approvals(repository_id=repository_id)
        return tuple(self._expire_if_needed(item) for item in items)

    def _expire_if_needed(self, req: ApprovalRequest) -> ApprovalRequest:
        if req.status in {"pending", "approved"} and self._clock() > req.expires_at:
            expired = req.model_copy(update={"status": "expired"})
            self._store.save_approval(expired)
            return expired
        return req


class ApprovalApiBoundary:
    """Authenticated API boundary ready for Milestone 6 FastAPI route wiring."""

    def __init__(self, service: ApprovalService, authenticator: Authenticator) -> None:
        self._service = service
        self._auth = authenticator

    def create_approval_request(
        self,
        auth_token: str | None,
        payload: CreateApprovalRequestPayload,
    ) -> ApprovalResponse:
        self._auth.authenticate(auth_token)
        req, created = self._service.create_request(payload)
        return ApprovalResponse(request=req, created=created)

    def get_approval_request(self, auth_token: str | None, approval_id: UUID) -> ApprovalResponse:
        self._auth.authenticate(auth_token)
        return ApprovalResponse(request=self._service.get_request(approval_id), created=False)

    def approve_request(
        self,
        auth_token: str | None,
        approval_id: UUID,
        comment: str = "",
    ) -> ApprovalResponse:
        actor = self._auth.authenticate(auth_token)
        req = self._service.submit_decision(
            approval_id,
            actor.actor_id,
            ApprovalDecisionPayload(decision="approved", comment=comment),
        )
        return ApprovalResponse(request=req, created=False)

    def reject_request(
        self,
        auth_token: str | None,
        approval_id: UUID,
        comment: str = "",
    ) -> ApprovalResponse:
        actor = self._auth.authenticate(auth_token)
        req = self._service.submit_decision(
            approval_id,
            actor.actor_id,
            ApprovalDecisionPayload(decision="rejected", comment=comment),
        )
        return ApprovalResponse(request=req, created=False)

    def request_changes(
        self,
        auth_token: str | None,
        approval_id: UUID,
        comment: str = "",
    ) -> ApprovalResponse:
        actor = self._auth.authenticate(auth_token)
        req = self._service.submit_decision(
            approval_id,
            actor.actor_id,
            ApprovalDecisionPayload(decision="changes_requested", comment=comment),
        )
        return ApprovalResponse(request=req, created=False)

    def get_approval_history(
        self,
        auth_token: str | None,
        repository_id: str | None = None,
    ) -> ApprovalHistoryResponse:
        self._auth.authenticate(auth_token)
        return ApprovalHistoryResponse(items=self._service.list_history(repository_id=repository_id))
