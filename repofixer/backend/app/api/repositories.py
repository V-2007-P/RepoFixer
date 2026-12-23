"""Versioned REST endpoints for repository connection, indexing, status, and deletion."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import AuthenticatedUser, get_coordinator, get_current_user, get_store, require_api_token
from app.api.schemas import (
    ConnectRepositoryRequest,
    DeleteRepositoryResponse,
    IndexRepositoryRequest,
    IndexingStatusResponse,
    RepositoryCompatibilityResponse,
    RepositoryListResponse,
    RepositorySummary,
)
from app.core.errors import RepositoryNotFoundError
from app.models.repository import SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator

router = APIRouter(
    prefix="/api/v1/repositories",
    tags=["repositories"],
    dependencies=[Depends(require_api_token)],
)


@router.post("", response_model=RepositorySummary)
def connect_repository(
    payload: ConnectRepositoryRequest,
    response: Response,
    current_user: AuthenticatedUser = Depends(get_current_user),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> RepositorySummary:
    repo, job, created = coordinator.connect_repository(
        repository_url=payload.repository_url,
        branch=payload.branch,
        auto_index=payload.auto_index,
        owner_user_id=current_user.user_id,
    )
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return RepositorySummary.from_record(repo, job)


@router.get("", response_model=RepositoryListResponse)
def list_repositories(
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> RepositoryListResponse:
    repos = store.list_repositories(
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    items = tuple(
        RepositorySummary.from_record(
            repo,
            store.get_latest_job(repo.repository_id),
            coordinator.get_cached_compatibility(
                repo.repository_id,
                expected_commit_sha=repo.current_commit_sha,
            ),
        )
        for repo in repos
        if repo.status != "deleting"
    )
    return RepositoryListResponse(items=items)


def _require_owned_repo(
    store: SqliteRepositoryStore,
    repository_id: UUID,
    current_user: AuthenticatedUser,
):
    repo = store.get_repository(
        repository_id,
        owner_user_id=current_user.user_id,
        include_legacy=current_user.include_legacy,
    )
    if repo is None or repo.status == "deleting":
        raise RepositoryNotFoundError("repository not found")
    return repo


@router.get("/{repository_id}", response_model=RepositorySummary)
def get_repository(
    repository_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> RepositorySummary:
    repo = _require_owned_repo(store, repository_id, current_user)
    job = store.get_latest_job(repository_id)
    compat = coordinator.get_cached_compatibility(
        repository_id,
        expected_commit_sha=repo.current_commit_sha,
    )
    return RepositorySummary.from_record(repo, job, compat)


@router.get("/{repository_id}/compatibility", response_model=RepositoryCompatibilityResponse)
def get_repository_compatibility(
    repository_id: UUID,
    refresh: bool = False,
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> RepositoryCompatibilityResponse:
    _require_owned_repo(store, repository_id, current_user)
    result = coordinator.get_compatibility(repository_id, refresh=refresh)
    return RepositoryCompatibilityResponse.from_result(result)


@router.get("/{repository_id}/status", response_model=IndexingStatusResponse)
def get_repository_status(
    repository_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
) -> IndexingStatusResponse:
    _require_owned_repo(store, repository_id, current_user)
    job = store.get_latest_job(repository_id)
    if job is None:
        raise RepositoryNotFoundError("no indexing job found for repository")
    return IndexingStatusResponse.from_record(job)


@router.post(
    "/{repository_id}/index",
    response_model=IndexingStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def index_repository(
    repository_id: UUID,
    payload: IndexRepositoryRequest | None = None,
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> IndexingStatusResponse:
    _require_owned_repo(store, repository_id, current_user)
    req = payload or IndexRepositoryRequest()
    job = coordinator.enqueue_indexing(
        repository_id,
        branch=req.branch,
        commit=req.commit,
    )
    return IndexingStatusResponse.from_record(job)


@router.delete("/{repository_id}", response_model=DeleteRepositoryResponse)
def delete_repository(
    repository_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    store: SqliteRepositoryStore = Depends(get_store),
    coordinator: RepositoryIndexingCoordinator = Depends(get_coordinator),
) -> DeleteRepositoryResponse:
    _require_owned_repo(store, repository_id, current_user)
    coordinator.delete_repository(repository_id)
    return DeleteRepositoryResponse(deleted=True, repository_id=repository_id)
