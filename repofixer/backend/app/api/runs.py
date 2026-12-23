"""Versioned REST endpoints for intelligent patch-generation runs and quota visibility."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from app.agents.coordinator import PatchGenerationCoordinator
from app.agents.models import GenerationUsageSummary, IssueInput, PatchRunSummary
from app.api.deps import AuthenticatedUser, get_current_user, get_patch_coordinator, require_api_token
from app.api.schemas import (
    CreatePatchRunRequest,
    PatchRunDetailResponse,
    PatchRunListResponse,
)

router = APIRouter(
    tags=["runs"],
    dependencies=[Depends(require_api_token)],
)


@router.post(
    "/api/v1/repositories/{repository_id}/runs",
    response_model=PatchRunSummary,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_patch_run(
    repository_id: UUID,
    payload: CreatePatchRunRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    coordinator: PatchGenerationCoordinator = Depends(get_patch_coordinator),
) -> PatchRunSummary:
    issue = IssueInput(
        title=payload.title,
        description=payload.description,
        labels=payload.labels,
        issue_url=payload.issue_url,
        repository_id=str(repository_id),
    )
    record, _ = coordinator.enqueue_run(
        repository_id=repository_id,
        issue=issue,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    return coordinator.summarize(record)


@router.get("/api/v1/runs", response_model=PatchRunListResponse)
def list_patch_runs(
    repository_id: UUID | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    current_user: AuthenticatedUser = Depends(get_current_user),
    coordinator: PatchGenerationCoordinator = Depends(get_patch_coordinator),
) -> PatchRunListResponse:
    records = coordinator.list_runs(
        repository_id=repository_id,
        limit=limit,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    return PatchRunListResponse(
        items=tuple(coordinator.summarize(record) for record in records)
    )


@router.get("/api/v1/runs/quota", response_model=GenerationUsageSummary)
def get_generation_quota(
    coordinator: PatchGenerationCoordinator = Depends(get_patch_coordinator),
) -> GenerationUsageSummary:
    return coordinator.generation_usage()


@router.get("/api/v1/runs/{run_id}", response_model=PatchRunDetailResponse)
def get_patch_run(
    run_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    coordinator: PatchGenerationCoordinator = Depends(get_patch_coordinator),
) -> PatchRunDetailResponse:
    record = coordinator.get_run(
        run_id,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    return PatchRunDetailResponse.from_record(record)
