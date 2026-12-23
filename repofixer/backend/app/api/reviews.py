"""Versioned REST endpoints for M4 execution, M5 human approval, and M5 GitHub publication."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, status

from app.agents.review_service import (
    ExecutionNotFoundError,
    ReviewExecutionCoordinator,
    ReviewStateError,
)
from app.api.deps import AuthenticatedUser, get_current_user, get_patch_run_store, get_review_coordinator, require_api_token
from app.core.errors import PatchRunNotFoundError
from app.api.schemas import (
    ApproveRunRequest,
    PublishRunRequest,
    RunApprovalResponse,
    RunExecutionResponse,
    RunPublicationResponse,
    RunReviewResponse,
)

router = APIRouter(
    tags=["reviews"],
    dependencies=[Depends(require_api_token)],
)


def _require_owned_run(
    run_id: UUID,
    current_user: AuthenticatedUser,
    run_store,
) -> None:
    if run_store.get_run(
        run_id,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    ) is None:
        raise PatchRunNotFoundError(f"patch run {run_id} was not found")


@router.post(
    "/api/v1/runs/{run_id}/execute",
    response_model=RunExecutionResponse,
    status_code=status.HTTP_200_OK,
)
def execute_run(
    run_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    run_store=Depends(get_patch_run_store),
    coordinator: ReviewExecutionCoordinator = Depends(get_review_coordinator),
) -> RunExecutionResponse:
    _require_owned_run(run_id, current_user, run_store)
    try:
        record = coordinator.execute_run(run_id)
    except ReviewStateError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error
    return RunExecutionResponse.from_record(record)


@router.get(
    "/api/v1/runs/{run_id}/execution",
    response_model=RunExecutionResponse,
    status_code=status.HTTP_200_OK,
)
def get_run_execution(
    run_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    run_store=Depends(get_patch_run_store),
    coordinator: ReviewExecutionCoordinator = Depends(get_review_coordinator),
) -> RunExecutionResponse:
    _require_owned_run(run_id, current_user, run_store)
    try:
        record = coordinator.get_execution(run_id)
    except ExecutionNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "execution_not_found", "message": str(error)},
        ) from error
    return RunExecutionResponse.from_record(record)


@router.get(
    "/api/v1/runs/{run_id}/review",
    response_model=RunReviewResponse,
    status_code=status.HTTP_200_OK,
)
def get_run_review(
    run_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    run_store=Depends(get_patch_run_store),
    coordinator: ReviewExecutionCoordinator = Depends(get_review_coordinator),
) -> RunReviewResponse:
    _require_owned_run(run_id, current_user, run_store)
    run, patch_sha256, exec_rec, approval_req, pub_state = coordinator.get_review_state(run_id)
    return RunReviewResponse(
        run_id=run.run_id,
        repository_id=run.repository_id,
        commit_sha=run.commit_sha,
        run_status=run.status,
        patch_sha256=patch_sha256,
        execution=RunExecutionResponse.from_record(exec_rec) if exec_rec is not None else None,
        approval=RunApprovalResponse.from_request(run.run_id, approval_req) if approval_req is not None else None,
        publication=(
            RunPublicationResponse.from_state(run.run_id, approval_req, pub_state)
            if approval_req is not None and pub_state is not None
            else None
        ),
    )


@router.post(
    "/api/v1/runs/{run_id}/approval",
    response_model=RunApprovalResponse,
    status_code=status.HTTP_200_OK,
)
def approve_or_reject_run(
    run_id: UUID,
    payload: ApproveRunRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    run_store=Depends(get_patch_run_store),
    coordinator: ReviewExecutionCoordinator = Depends(get_review_coordinator),
) -> RunApprovalResponse:
    _require_owned_run(run_id, current_user, run_store)
    try:
        req = coordinator.decide_approval(
            run_id,
            actor=current_user.github_login,
            decision=payload.decision,
            comment=payload.comment,
            base_branch=payload.base_branch,
            expected_patch_sha256=payload.expected_patch_sha256,
            expected_base_commit_sha=payload.expected_base_commit_sha,
        )
    except ReviewStateError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error
    return RunApprovalResponse.from_request(run_id, req)


@router.post(
    "/api/v1/runs/{run_id}/publish",
    response_model=RunPublicationResponse,
    status_code=status.HTTP_200_OK,
)
def publish_run(
    run_id: UUID,
    payload: PublishRunRequest | None = Body(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
    run_store=Depends(get_patch_run_store),
    coordinator: ReviewExecutionCoordinator = Depends(get_review_coordinator),
) -> RunPublicationResponse:
    _require_owned_run(run_id, current_user, run_store)
    try:
        result = coordinator.publish_run(
            run_id,
            expected_approval_id=payload.expected_approval_id if payload is not None else None,
            expected_patch_sha256=payload.expected_patch_sha256 if payload is not None else None,
            expected_base_commit_sha=payload.expected_base_commit_sha if payload is not None else None,
        )
    except ReviewStateError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error
    if result.status in {"pending_approval", "rejected", "changes_requested", "expired", "stale"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": f"publication_{result.status}", "message": result.failure_reason or result.status},
        )
    if result.status == "blocked":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "publication_blocked", "message": result.failure_reason or "Publication is blocked."},
        )
    if result.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"code": "publication_failed", "message": result.failure_reason or "GitHub publication failed."},
        )
    return RunPublicationResponse.from_result(run_id, result)
