"""FastAPI application factory, lifespan management, CORS, and sanitized error handling."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agents.coordinator import PatchGenerationCoordinator
from app.agents.review_service import ReviewExecutionCoordinator
from app.api.action_approvals import ActionApprovalService, router as action_approvals_router
from app.api.approval import ApprovalService
from app.api.auth import router as auth_router
from app.api.preflight import router as preflight_router
from app.api.repositories import router as repositories_router
from app.api.reviews import router as reviews_router
from app.api.runs import router as runs_router
from app.core.config import (
    AgentGenerationSettings,
    ApiSettings,
    ApprovalSettings,
    AuthSessionSettings,
    ExecutionSettings,
    GitHubAppSettings,
    GitHubSettings,
    INTERNAL_STATE_BASE,
    IndexingSettings,
    IngestionSettings,
    load_backend_dotenv,
)
from app.core.crypto import TokenCipher
from app.core.errors import (
    GenerationQuotaError,
    IndexingConflictError,
    InvalidRepositoryUrlError,
    PatchGenerationDisabledError,
    PatchRunNotFoundError,
    PreflightError,
    QueueFullError,
    RepositoryError,
    RepositoryNotFoundError,
    RepositoryNotReadyError,
)
from app.models.action_approval import SqliteActionApprovalStore
from app.models.approval import SqliteApprovalStore
from app.models.auth import SqliteAuthStore
from app.models.execution import SqliteExecutionStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.qdrant import QdrantError


class _PayloadTooLargeError(Exception):
    pass


class _BodySizeLimitMiddleware:
    """ASGI middleware enforcing max_request_bytes on streaming/chunked and Content-Length bodies."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"code": "payload_too_large", "message": "Request body exceeds size limit"},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"code": "invalid_content_length", "message": "Invalid Content-Length header"},
                )
                await resp(scope, receive, send)
                return

        total_bytes = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal total_bytes, exceeded
            message = await receive()
            if message["type"] == "http.request":
                total_bytes += len(message.get("body", b""))
                if total_bytes > self.max_bytes:
                    exceeded = True
                    raise _PayloadTooLargeError()
            return message

        async def tracked_send(message) -> None:
            nonlocal response_started
            if exceeded:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _PayloadTooLargeError:
            pass
        if exceeded and not response_started:
            resp = JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={"code": "payload_too_large", "message": "Request body exceeds size limit"},
            )
            await resp(scope, receive, send)


def create_app(
    *,
    api_settings: ApiSettings | None = None,
    approval_settings: ApprovalSettings | None = None,
    indexing_settings: IndexingSettings | None = None,
    coordinator: RepositoryIndexingCoordinator | None = None,
    store: SqliteRepositoryStore | None = None,
    patch_coordinator: PatchGenerationCoordinator | None = None,
    patch_run_store: SqlitePatchRunStore | None = None,
    review_coordinator: ReviewExecutionCoordinator | None = None,
    execution_settings: ExecutionSettings | None = None,
    github_settings: GitHubSettings | None = None,
    github_app_settings: GitHubAppSettings | None = None,
    auth_settings: AuthSessionSettings | None = None,
    agent_settings: AgentGenerationSettings | None = None,
    lock_path: Path | None = None,
    api_token: str | None = None,
    load_env: bool = True,
) -> FastAPI:
    if load_env:
        load_backend_dotenv()
    cfg = api_settings or ApiSettings()
    app_settings = approval_settings or ApprovalSettings()
    idx_settings = indexing_settings or IndexingSettings()
    gen_settings = agent_settings or AgentGenerationSettings()
    resolved_auth_settings = auth_settings or AuthSessionSettings()
    resolved_gh_app_settings = github_app_settings or GitHubAppSettings()

    from app.execution.preflight_service import RepositoryPreflightService
    from app.ingestion.service import RepositoryIngestionService
    from app.integrations.github_app import GitHubAppHttpClient, UserGitHubCredentialProvider
    from app.models.preflight import SqlitePreflightStore

    resolved_cipher = (
        TokenCipher(resolved_auth_settings.encryption_key)
        if resolved_auth_settings.encryption_key
        else None
    )
    resolved_store = store or SqliteRepositoryStore(app_settings.db_path)
    resolved_auth_store = SqliteAuthStore(resolved_store._db_path, cipher=resolved_cipher)
    resolved_gh_app_client = GitHubAppHttpClient(resolved_gh_app_settings)
    resolved_cred_provider = UserGitHubCredentialProvider(
        auth_store=resolved_auth_store,
        app_client=resolved_gh_app_client,
        auth_settings=resolved_auth_settings,
        github_settings=github_settings or GitHubSettings(),
    )
    resolved_lock = SingleInstanceLock(lock_path or (app_settings.db_path.parent / "repofixer.lock"))
    resolved_coord = coordinator or RepositoryIndexingCoordinator(
        store=resolved_store,
        lock=resolved_lock,
        settings=idx_settings,
        ingestion_service=RepositoryIngestionService(
            settings=IngestionSettings(),
            credential_provider=resolved_cred_provider,
        ),
    )
    resolved_patch_store = patch_run_store or SqlitePatchRunStore(resolved_store._db_path)
    resolved_patch_coord = patch_coordinator or PatchGenerationCoordinator(
        store=resolved_patch_store,
        repository_store=resolved_store,
        indexing_coordinator=resolved_coord,
        settings=gen_settings,
    )
    resolved_exec_store = SqliteExecutionStore(resolved_store._db_path)
    resolved_approval_store = SqliteApprovalStore(resolved_store._db_path)
    resolved_approval_service = ApprovalService(store=resolved_approval_store, settings=app_settings)
    resolved_action_approval_store = SqliteActionApprovalStore(resolved_store._db_path)
    resolved_action_approval_service = ActionApprovalService(
        store=resolved_action_approval_store,
        default_ttl_seconds=app_settings.approval_ttl_seconds,
    )
    resolved_preflight_store = SqlitePreflightStore(resolved_store._db_path)
    resolved_preflight_service = RepositoryPreflightService(
        repository_store=resolved_store,
        preflight_store=resolved_preflight_store,
        ingestion_service=resolved_coord._ingestion,
        action_approval_service=resolved_action_approval_service,
        execution_settings=execution_settings or ExecutionSettings(),
    )
    resolved_review_coord = review_coordinator or ReviewExecutionCoordinator(
        patch_run_store=resolved_patch_store,
        repository_store=resolved_store,
        execution_store=resolved_exec_store,
        approval_service=resolved_approval_service,
        approval_store=resolved_approval_store,
        ingestion_service=resolved_coord._ingestion,
        execution_settings=execution_settings or ExecutionSettings(),
        github_settings=github_settings or GitHubSettings(),
        agent_settings=gen_settings,
        rate_limiter=resolved_patch_coord._rate_limiter,
        compatibility_provider=resolved_coord.get_cached_compatibility,
        action_approval_service=resolved_action_approval_service,
        credential_provider=resolved_cred_provider,
        preflight_provider=resolved_preflight_store.get_profile,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_coord.startup()
        try:
            resolved_patch_coord.startup()
            resolved_review_coord.startup()
            try:
                yield
            finally:
                resolved_patch_coord.shutdown()
        finally:
            resolved_coord.shutdown()

    app = FastAPI(title="RepoFixer API", version="0.1.0", lifespan=lifespan)
    app.state.repository_store = resolved_store
    app.state.indexing_coordinator = resolved_coord
    app.state.patch_run_store = resolved_patch_store
    app.state.patch_coordinator = resolved_patch_coord
    app.state.review_coordinator = resolved_review_coord
    app.state.action_approval_service = resolved_action_approval_service
    app.state.preflight_store = resolved_preflight_store
    app.state.preflight_service = resolved_preflight_service
    app.state.auth_store = resolved_auth_store
    app.state.auth_settings = resolved_auth_settings
    app.state.github_app_settings = resolved_gh_app_settings
    app.state.github_app_client = resolved_gh_app_client
    app.state.github_credential_provider = resolved_cred_provider
    app.state.api_token = api_token
    app.state.api_token_env_var = cfg.api_token_env_var

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
    )
    app.add_middleware(_BodySizeLimitMiddleware, max_bytes=cfg.max_request_bytes)

    @app.exception_handler(InvalidRepositoryUrlError)
    async def handle_invalid_url(_: Request, exc: InvalidRepositoryUrlError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"code": "invalid_repository_url", "message": str(exc)},
        )

    @app.exception_handler(RepositoryNotFoundError)
    async def handle_not_found(_: Request, exc: RepositoryNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "not_found", "message": str(exc)},
        )

    @app.exception_handler(IndexingConflictError)
    async def handle_conflict(_: Request, exc: IndexingConflictError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"code": "conflict", "message": str(exc)},
        )

    @app.exception_handler(QueueFullError)
    async def handle_queue_full(_: Request, exc: QueueFullError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": "5"},
            content={"code": "indexing_queue_full", "message": str(exc)},
        )

    @app.exception_handler(PreflightError)
    async def handle_preflight(_: Request, exc: PreflightError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"code": exc.code, "message": str(exc)},
        )

    @app.exception_handler(QdrantError)
    async def handle_qdrant_error(_: Request, __: QdrantError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"code": "qdrant_unavailable", "message": "Vector store operation failed."},
        )

    @app.exception_handler(RepositoryError)
    async def handle_repo_error(_: Request, exc: RepositoryError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": "repository_error", "message": str(exc)},
        )

    @app.exception_handler(PatchRunNotFoundError)
    async def handle_patch_run_not_found(_: Request, exc: PatchRunNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "not_found", "message": str(exc)},
        )

    @app.exception_handler(RepositoryNotReadyError)
    async def handle_repo_not_ready(_: Request, exc: RepositoryNotReadyError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"code": "repository_not_ready", "message": str(exc)},
        )

    @app.exception_handler(PatchGenerationDisabledError)
    async def handle_generation_disabled(_: Request, exc: PatchGenerationDisabledError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"code": "generation_disabled", "message": str(exc)},
        )

    @app.exception_handler(GenerationQuotaError)
    async def handle_generation_quota(_: Request, exc: GenerationQuotaError) -> JSONResponse:
        retry_after = str(exc.retry_after_seconds if exc.retry_after_seconds is not None else 60)
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": retry_after},
            content={"code": "generation_quota_exhausted", "message": str(exc)},
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(auth_router)
    app.include_router(preflight_router)
    app.include_router(repositories_router)
    app.include_router(runs_router)
    app.include_router(action_approvals_router)
    app.include_router(reviews_router)
    return app
