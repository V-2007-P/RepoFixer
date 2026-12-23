"""FastAPI lifespan dependencies, multi-tenant session auth, CSRF, and dev bearer auth."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import os
from typing import Literal

from fastapi import Depends, Header, HTTPException, Request, status

from app.agents.coordinator import PatchGenerationCoordinator
from app.agents.review_service import ReviewExecutionCoordinator
from app.core.config import AuthSessionSettings
from app.core.crypto import verify_session_token
from app.integrations.github_app import GitHubAppClient, GitHubCredentialProvider
from app.models.auth import SqliteAuthStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    user_id: str
    github_login: str
    auth_method: Literal["session", "dev_bearer"]
    include_legacy: bool = False
    csrf_token: str | None = None


def _auth_settings(request: Request) -> AuthSessionSettings:
    return getattr(request.app.state, "auth_settings", None) or AuthSessionSettings()


def get_current_user(
    request: Request,
    authorization: str | None = Header(default=None),
    x_csrf_token: str | None = Header(default=None, alias="X-CSRF-Token"),
) -> AuthenticatedUser:
    settings = _auth_settings(request)
    auth_store: SqliteAuthStore | None = getattr(request.app.state, "auth_store", None)

    # 1. Cookie-backed user session (multi-tenant primary auth)
    cookie_val = request.cookies.get(settings.session_cookie_name)
    if cookie_val and settings.session_secret and auth_store is not None:
        payload = verify_session_token(cookie_val, settings.session_secret)
        if payload is None or not isinstance(payload.get("sid"), str):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "unauthorized", "message": "Invalid or expired session"},
            )
        session = auth_store.get_active_session(payload["sid"])
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "unauthorized", "message": "Session expired or revoked"},
            )
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if not x_csrf_token or not hmac.compare_digest(x_csrf_token.strip(), session.csrf_token):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={"code": "csrf_invalid", "message": "Missing or invalid CSRF token"},
                )
        user = auth_store.get_user(session.user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "unauthorized", "message": "User account not found"},
            )
        return AuthenticatedUser(
            user_id=user.user_id,
            github_login=user.github_login,
            auth_method="session",
            include_legacy=False,
            csrf_token=session.csrf_token,
        )

    # 2. Explicit local developer Bearer token mode (disabled in production)
    if settings.is_production or not settings.allow_local_dev_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "GitHub sign-in required"},
        )

    expected = getattr(request.app.state, "api_token", None)
    if expected is None:
        env_var = getattr(request.app.state, "api_token_env_var", "REPOFIXER_API_TOKEN")
        expected = os.getenv(env_var, "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "API token is not configured"},
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "Missing bearer token"},
        )
    presented = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(presented, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "Invalid API token"},
        )
    return AuthenticatedUser(
        user_id=settings.legacy_dev_user_id,
        github_login="operator",
        auth_method="dev_bearer",
        include_legacy=True,
        csrf_token=None,
    )


def require_api_token(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    return current_user


def get_store(request: Request) -> SqliteRepositoryStore:
    return request.app.state.repository_store


def get_coordinator(request: Request) -> RepositoryIndexingCoordinator:
    return request.app.state.indexing_coordinator


def get_patch_coordinator(request: Request) -> PatchGenerationCoordinator:
    return request.app.state.patch_coordinator


def get_patch_run_store(request: Request) -> SqlitePatchRunStore:
    return request.app.state.patch_run_store


def get_review_coordinator(request: Request) -> ReviewExecutionCoordinator:
    return request.app.state.review_coordinator


def get_auth_store(request: Request) -> SqliteAuthStore:
    return request.app.state.auth_store


def get_github_app_client(request: Request) -> GitHubAppClient:
    return request.app.state.github_app_client


def get_credential_provider(request: Request) -> GitHubCredentialProvider:
    return request.app.state.github_credential_provider
