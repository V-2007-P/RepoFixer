"""Centralized HITL action-approval service and FastAPI endpoints."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import AuthenticatedUser, get_current_user, get_store, require_api_token
from app.models.repository import SqliteRepositoryStore
from app.core.errors import ApprovalError
from app.execution.dependencies import ParsedDependencyManifest
from app.models.action_approval import (
    ActionApprovalAuditEvent,
    ActionApprovalRequest,
    ActionApprovalStatus,
    ActionApprovalType,
    ActionDependencyItem,
    SqliteActionApprovalStore,
    compute_action_binding_digest,
)


def build_dependency_items_from_manifest(
    parsed: ParsedDependencyManifest,
) -> tuple[ActionDependencyItem, ...]:
    """Auto-discover dependency items from parsed manifests (never user-supplied)."""
    items: list[ActionDependencyItem] = []
    for spec in (*parsed.runtime_deps, *parsed.test_deps, *parsed.dev_deps):
        items.append(
            ActionDependencyItem(
                package_name=spec.name,
                normalized_name=spec.normalized_name,
                version_spec=spec.specifier,
                source=spec.source_manifest or "pypi",
                hashes=spec.hashes,
                purpose=spec.group,
            )
        )
    return tuple(items)


class ActionApprovalService:
    """Server-side lifecycle, binding verification, and audit trail for privileged actions."""

    def __init__(
        self,
        store: SqliteActionApprovalStore,
        *,
        default_ttl_seconds: int = 3600,
    ) -> None:
        self._store = store
        self._default_ttl_seconds = default_ttl_seconds

    def request_action(
        self,
        *,
        repository_id: UUID,
        execution_context_id: str,
        commit_sha: str,
        action_type: ActionApprovalType,
        requested_action: str,
        purpose: str,
        dependencies: tuple[ActionDependencyItem, ...] = (),
        network_targets: tuple[str, ...] = (),
        docker_image: str | None = None,
        command: tuple[str, ...] = (),
        ttl_seconds: int | None = None,
    ) -> tuple[ActionApprovalRequest, bool]:
        return self._store.create_or_get_active(
            repository_id=repository_id,
            execution_context_id=execution_context_id,
            commit_sha=commit_sha,
            action_type=action_type,
            requested_action=requested_action,
            purpose=purpose,
            dependencies=dependencies,
            network_targets=network_targets,
            docker_image=docker_image,
            command=command,
            ttl_seconds=ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds,
        )

    def get_request(self, action_approval_id: UUID) -> ActionApprovalRequest:
        req = self._store.get_request(action_approval_id)
        if req is None:
            raise ApprovalError(f"action approval {action_approval_id} not found")
        return req

    def list_requests(
        self,
        *,
        repository_id: UUID | None = None,
        execution_context_id: str | None = None,
        status_filter: ActionApprovalStatus | None = None,
        limit: int = 50,
    ) -> tuple[ActionApprovalRequest, ...]:
        return self._store.list_requests(
            repository_id=repository_id,
            execution_context_id=execution_context_id,
            status=status_filter,
            limit=limit,
        )

    def list_audit_events(self, action_approval_id: UUID) -> tuple[ActionApprovalAuditEvent, ...]:
        self.get_request(action_approval_id)
        return self._store.list_audit_events(action_approval_id)

    def decide(
        self,
        action_approval_id: UUID,
        *,
        decision: Literal["approved", "rejected", "revoked"],
        actor: str,
        reason: str = "",
    ) -> ActionApprovalRequest:
        clean_actor = actor.strip()
        if not clean_actor:
            raise ApprovalError("actor identity is required")
        return self._store.transition(
            action_approval_id,
            to_status=decision,
            actor=clean_actor,
            reason=reason.strip(),
        )

    def verify_for_execution(
        self,
        action_approval_id: UUID,
        *,
        repository_id: UUID,
        execution_context_id: str,
        commit_sha: str,
        action_type: ActionApprovalType,
        dependencies: tuple[ActionDependencyItem, ...] = (),
        network_targets: tuple[str, ...] = (),
        docker_image: str | None = None,
        command: tuple[str, ...] = (),
        allow_consumed: bool = False,
    ) -> ActionApprovalRequest:
        """Revalidate server-side approval state and exact scope binding before executing."""
        req = self.get_request(action_approval_id)
        allowed_statuses = {"approved", "consumed"} if allow_consumed else {"approved"}
        if req.status not in allowed_statuses:
            raise ApprovalError(
                f"action approval '{action_approval_id}' is '{req.status}' and cannot authorize execution"
            )
        expected_digest = compute_action_binding_digest(
            repository_id=repository_id,
            execution_context_id=execution_context_id,
            commit_sha=commit_sha,
            action_type=action_type,
            dependencies=dependencies,
            network_targets=network_targets,
            docker_image=docker_image,
            command=command,
        )
        if (
            req.repository_id != repository_id
            or req.execution_context_id != execution_context_id
            or req.commit_sha != commit_sha
            or req.action_type != action_type
            or req.binding_digest != expected_digest
        ):
            raise ApprovalError(
                "action approval binding mismatch: approval does not authorize this repository, context, or scope"
            )
        return req

    def mark_consumed(
        self,
        action_approval_id: UUID,
        *,
        actor: str = "system",
        reason: str = "action executed",
    ) -> ActionApprovalRequest:
        return self._store.transition(
            action_approval_id,
            to_status="consumed",
            actor=actor,
            reason=reason,
        )


class ActionApprovalDecisionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected", "revoked"]
    reason: str = Field(default="", max_length=1000)


class ActionApprovalDetailResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    request: ActionApprovalRequest
    audit_trail: tuple[ActionApprovalAuditEvent, ...]


class ActionApprovalListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[ActionApprovalRequest, ...]


def _get_action_approval_service(request: Request) -> ActionApprovalService:
    return request.app.state.action_approval_service


router = APIRouter(
    tags=["action-approvals"],
    dependencies=[Depends(require_api_token)],
)


@router.get("/api/v1/action-approvals", response_model=ActionApprovalListResponse)
def list_action_approvals(
    repository_id: UUID | None = Query(default=None),
    execution_context_id: str | None = Query(default=None),
    status_filter: ActionApprovalStatus | None = Query(default=None, alias="status"),
    current_user: AuthenticatedUser = Depends(get_current_user),
    repo_store: SqliteRepositoryStore = Depends(get_store),
    service: ActionApprovalService = Depends(_get_action_approval_service),
) -> ActionApprovalListResponse:
    owned_repos = {
        r.repository_id
        for r in repo_store.list_repositories(
            owner_user_id=current_user.user_id,
            include_legacy=current_user.include_legacy,
        )
    }
    if repository_id is not None and repository_id not in owned_repos and not current_user.include_legacy:
        return ActionApprovalListResponse(items=())
    items = tuple(
        item
        for item in service.list_requests(
            repository_id=repository_id,
            execution_context_id=execution_context_id,
            status_filter=status_filter,
        )
        if item.repository_id in owned_repos
        or (current_user.include_legacy and repo_store.get_repository(item.repository_id) is None)
    )
    return ActionApprovalListResponse(items=items)


@router.get("/api/v1/action-approvals/{action_approval_id}", response_model=ActionApprovalDetailResponse)
def get_action_approval(
    action_approval_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    repo_store: SqliteRepositoryStore = Depends(get_store),
    service: ActionApprovalService = Depends(_get_action_approval_service),
) -> ActionApprovalDetailResponse:
    try:
        req = service.get_request(action_approval_id)
        if (
            repo_store.get_repository(
                req.repository_id,
                owner_user_id=current_user.user_id,
                include_legacy=current_user.include_legacy,
            )
            is None
            and not (current_user.include_legacy and repo_store.get_repository(req.repository_id) is None)
        ):
            raise ApprovalError(f"action approval '{action_approval_id}' was not found")
        trail = service.list_audit_events(action_approval_id)
    except ApprovalError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "action_approval_not_found", "message": str(error)},
        ) from error
    return ActionApprovalDetailResponse(request=req, audit_trail=trail)


@router.post("/api/v1/action-approvals/{action_approval_id}/decision", response_model=ActionApprovalDetailResponse)
def decide_action_approval(
    action_approval_id: UUID,
    payload: ActionApprovalDecisionPayload,
    current_user: AuthenticatedUser = Depends(get_current_user),
    repo_store: SqliteRepositoryStore = Depends(get_store),
    service: ActionApprovalService = Depends(_get_action_approval_service),
) -> ActionApprovalDetailResponse:
    try:
        existing = service.get_request(action_approval_id)
        if (
            repo_store.get_repository(
                existing.repository_id,
                owner_user_id=current_user.user_id,
                include_legacy=current_user.include_legacy,
            )
            is None
            and not (current_user.include_legacy and repo_store.get_repository(existing.repository_id) is None)
        ):
            raise ApprovalError(f"action approval '{action_approval_id}' was not found")
        req = service.decide(
            action_approval_id,
            decision=payload.decision,
            actor=current_user.github_login,
            reason=payload.reason,
        )
        trail = service.list_audit_events(action_approval_id)
    except ApprovalError as error:
        msg = str(error)
        code = status.HTTP_404_NOT_FOUND if "not found" in msg.lower() else status.HTTP_409_CONFLICT
        raise HTTPException(
            status_code=code,
            detail={"code": "action_approval_invalid_transition", "message": msg},
        ) from error
    return ActionApprovalDetailResponse(request=req, audit_trail=trail)
