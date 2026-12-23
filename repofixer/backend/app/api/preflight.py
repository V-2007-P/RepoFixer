"""Versioned REST endpoints for Repository Preflight & Readiness."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from app.api.deps import AuthenticatedUser, get_current_user, require_api_token
from app.execution.preflight_service import RepositoryPreflightService
from app.models.preflight import RepositoryPreflightProfile


class RunPreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    selected_python_version: str | None = None
    selected_project_root: str | None = None
    selected_test_command_id: str | None = None
    acknowledge_baseline_failures: bool = False


class PreflightProfileResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: RepositoryPreflightProfile | None = None


def _get_preflight_service(request: Request) -> RepositoryPreflightService:
    return request.app.state.preflight_service


router = APIRouter(
    prefix="/api/v1/repositories",
    tags=["preflight"],
    dependencies=[Depends(require_api_token)],
)


@router.get("/{repository_id}/preflight", response_model=PreflightProfileResponse)
def get_repository_preflight(
    repository_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: RepositoryPreflightService = Depends(_get_preflight_service),
) -> PreflightProfileResponse:
    profile = service.get_preflight(
        repository_id,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    return PreflightProfileResponse(profile=profile)


@router.post("/{repository_id}/preflight", response_model=PreflightProfileResponse)
def run_repository_preflight(
    repository_id: UUID,
    payload: RunPreflightRequest | None = None,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: RepositoryPreflightService = Depends(_get_preflight_service),
) -> PreflightProfileResponse:
    req = payload or RunPreflightRequest()
    try:
        profile = service.run_preflight(
            repository_id,
            owner_user_id=current_user.user_id,
            include_legacy=current_user.include_legacy,
            actor=current_user.github_login,
            selected_python_version=req.selected_python_version,
            selected_project_root=req.selected_project_root,
            selected_test_command_id=req.selected_test_command_id,
            acknowledge_baseline_failures=req.acknowledge_baseline_failures,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_preflight_request", "message": str(error)},
        ) from error
    return PreflightProfileResponse(profile=profile)
