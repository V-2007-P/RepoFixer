"""GitHub App OAuth, installation discovery, session, and webhook endpoints."""

from __future__ import annotations

import json
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import (
    AuthenticatedUser,
    get_auth_store,
    get_credential_provider,
    get_current_user,
    get_github_app_client,
)
from app.core.config import AuthSessionSettings, GitHubAppSettings
from app.core.crypto import sign_session_token, verify_github_webhook_signature, verify_session_token
from app.integrations.github_app import GitHubAppClient, GitHubCredentialError, GitHubCredentialProvider
from app.models.auth import ConnectionStatus, SqliteAuthStore


class AuthStartResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    authorize_url: str


class InstallStartResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    install_url: str


class InstallationView(BaseModel):
    model_config = ConfigDict(frozen=True)

    installation_id: int
    account_login: str
    account_type: str
    status: str


class AuthMeResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    authenticated: bool
    user_id: str | None = None
    github_login: str | None = None
    display_name: str = ""
    avatar_url: str = ""
    auth_method: str | None = None
    connection_status: ConnectionStatus = "disconnected"
    csrf_token: str | None = None
    installations: tuple[InstallationView, ...] = ()
    github_app_configured: bool = False
    local_dev_auth_enabled: bool = False


class AuthCallbackResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    authenticated: bool
    user_id: str
    github_login: str
    connection_status: ConnectionStatus
    redirect_to: str = "/"
    install_url: str | None = None
    csrf_token: str


class InstallCallbackResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    installation_id: int
    account_login: str
    status: str
    connection_status: ConnectionStatus
    redirect_to: str = "/repositories"


class InstallationRepositoryItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    full_name: str
    private: bool
    default_branch: str
    html_url: str
    clone_url: str


class InstallationRepositoryListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[InstallationRepositoryItem, ...] = Field(default=())
    connection_status: ConnectionStatus


def _validate_redirect_target(raw_redirect: str, auth_settings: AuthSessionSettings) -> str:
    candidate = (raw_redirect or "/").strip()
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    parsed = urlparse(candidate)
    base_parsed = urlparse(auth_settings.app_base_url)
    if (
        parsed.scheme in {"http", "https"}
        and parsed.netloc
        and parsed.scheme == base_parsed.scheme
        and parsed.netloc == base_parsed.netloc
    ):
        return candidate
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={"code": "invalid_redirect_url", "message": "Redirect URL is outside configured application origin."},
    )


def _auth_cfg(request: Request) -> AuthSessionSettings:
    return getattr(request.app.state, "auth_settings", None) or AuthSessionSettings()


def _app_cfg(request: Request) -> GitHubAppSettings:
    return getattr(request.app.state, "github_app_settings", None) or GitHubAppSettings()


router = APIRouter(tags=["auth"])


@router.get("/api/v1/auth/me", response_model=AuthMeResponse)
def get_auth_me(
    request: Request,
    auth_store: SqliteAuthStore = Depends(get_auth_store),
) -> AuthMeResponse:
    auth_cfg = _auth_cfg(request)
    app_cfg = _app_cfg(request)

    cookie_val = request.cookies.get(auth_cfg.session_cookie_name)
    if cookie_val and auth_cfg.session_secret:
        payload = verify_session_token(cookie_val, auth_cfg.session_secret)
        if payload and isinstance(payload.get("sid"), str):
            session = auth_store.get_active_session(payload["sid"])
            if session is not None:
                user = auth_store.get_user(session.user_id)
                if user is not None:
                    conn = auth_store.get_user_connection(user.user_id)
                    installs = auth_store.list_user_installations(user.user_id)
                    return AuthMeResponse(
                        authenticated=True,
                        user_id=user.user_id,
                        github_login=user.github_login,
                        display_name=user.display_name,
                        avatar_url=user.avatar_url,
                        auth_method="session",
                        connection_status=conn.status if conn is not None else "disconnected",
                        csrf_token=session.csrf_token,
                        installations=tuple(
                            InstallationView(
                                installation_id=i.installation_id,
                                account_login=i.account_login,
                                account_type=i.account_type,
                                status=i.status,
                            )
                            for i in installs
                        ),
                        github_app_configured=app_cfg.is_configured,
                        local_dev_auth_enabled=auth_cfg.allow_local_dev_auth and not auth_cfg.is_production,
                    )

    return AuthMeResponse(
        authenticated=False,
        connection_status="disconnected",
        github_app_configured=app_cfg.is_configured,
        local_dev_auth_enabled=auth_cfg.allow_local_dev_auth and not auth_cfg.is_production,
    )


@router.get("/api/v1/auth/github/start", response_model=AuthStartResponse)
def github_auth_start(
    request: Request,
    redirect_to: str = Query(default="/repositories"),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
    app_client: GitHubAppClient = Depends(get_github_app_client),
) -> AuthStartResponse:
    auth_cfg = _auth_cfg(request)
    app_cfg = _app_cfg(request)
    safe_redirect = _validate_redirect_target(redirect_to, auth_cfg)
    raw_state = auth_store.create_oauth_state(
        purpose="oauth_login",
        redirect_to=safe_redirect,
        ttl_seconds=auth_cfg.oauth_state_ttl_seconds,
    )
    try:
        url = app_client.build_authorize_url(raw_state, app_cfg.callback_url)
    except GitHubCredentialError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error
    return AuthStartResponse(authorize_url=url)


@router.get("/api/v1/auth/github/callback", response_model=AuthCallbackResponse)
def github_auth_callback(
    request: Request,
    response: Response,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
    app_client: GitHubAppClient = Depends(get_github_app_client),
) -> AuthCallbackResponse:
    if error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "github_oauth_denied", "message": f"GitHub authorization declined: {error}"},
        )
    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_oauth_callback", "message": "Missing authorization code or state."},
        )
    state_rec = auth_store.consume_oauth_state(state, expected_purpose="oauth_login")
    if state_rec is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_oauth_state", "message": "OAuth state is invalid, expired, or already used."},
        )

    auth_cfg = _auth_cfg(request)
    app_cfg = _app_cfg(request)
    try:
        token_resp = app_client.exchange_code_for_token(code, app_cfg.callback_url)
        gh_user = app_client.get_authenticated_user(token_resp.access_token)
        gh_installs = app_client.list_user_installations(token_resp.access_token)
    except GitHubCredentialError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc

    user = auth_store.upsert_github_user(
        github_user_id=gh_user.id,
        github_login=gh_user.login,
        display_name=gh_user.name,
        avatar_url=gh_user.avatar_url,
    )
    active_installs = [i for i in gh_installs if i.suspended_at is None]
    conn_status: ConnectionStatus = "connected" if active_installs else "pending_installation"
    auth_store.save_user_connection(
        user_id=user.user_id,
        github_user_id=gh_user.id,
        github_login=gh_user.login,
        status=conn_status,
        access_token=token_resp.access_token,
        refresh_token=token_resp.refresh_token,
    )
    for inst in gh_installs:
        auth_store.upsert_installation(
            installation_id=inst.id,
            owner_user_id=user.user_id,
            account_login=inst.account_login,
            account_type=inst.account_type,
            status="suspended" if inst.suspended_at else "active",
            permissions=inst.permissions,
        )

    session = auth_store.create_session(user.user_id, ttl_seconds=auth_cfg.session_ttl_seconds)
    signed = sign_session_token(
        {"sid": session.session_id, "uid": user.user_id, "exp": int(session.expires_at.timestamp())},
        auth_cfg.session_secret,
    )
    response.set_cookie(
        key=auth_cfg.session_cookie_name,
        value=signed,
        max_age=auth_cfg.session_ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=auth_cfg.cookie_secure,
        path="/",
    )

    install_url: str | None = None
    if not active_installs and app_cfg.app_slug:
        install_state = auth_store.create_oauth_state(
            purpose="app_install",
            user_id=user.user_id,
            redirect_to=state_rec.redirect_to,
            ttl_seconds=auth_cfg.oauth_state_ttl_seconds,
        )
        install_url = app_client.build_install_url(install_state)

    return AuthCallbackResponse(
        authenticated=True,
        user_id=user.user_id,
        github_login=user.github_login,
        connection_status=conn_status,
        redirect_to=state_rec.redirect_to,
        install_url=install_url,
        csrf_token=session.csrf_token,
    )


@router.get("/api/v1/auth/github/install", response_model=InstallStartResponse)
def github_install_start(
    request: Request,
    redirect_to: str = Query(default="/repositories"),
    current_user: AuthenticatedUser = Depends(get_current_user),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
    app_client: GitHubAppClient = Depends(get_github_app_client),
) -> InstallStartResponse:
    auth_cfg = _auth_cfg(request)
    safe_redirect = _validate_redirect_target(redirect_to, auth_cfg)
    raw_state = auth_store.create_oauth_state(
        purpose="app_install",
        user_id=current_user.user_id,
        redirect_to=safe_redirect,
        ttl_seconds=auth_cfg.oauth_state_ttl_seconds,
    )
    try:
        url = app_client.build_install_url(raw_state)
    except GitHubCredentialError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error
    return InstallStartResponse(install_url=url)


@router.get("/api/v1/auth/github/install/callback", response_model=InstallCallbackResponse)
def github_install_callback(
    installation_id: int = Query(..., ge=1),
    setup_action: str = Query(default="install"),
    state: str | None = Query(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
    app_client: GitHubAppClient = Depends(get_github_app_client),
) -> InstallCallbackResponse:
    redirect_to = "/repositories"
    if state:
        state_rec = auth_store.consume_oauth_state(state, expected_purpose="app_install")
        if state_rec is None or (state_rec.user_id and state_rec.user_id != current_user.user_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "invalid_install_state", "message": "Installation state is invalid or expired."},
            )
        redirect_to = state_rec.redirect_to

    try:
        inst = app_client.get_installation(installation_id)
    except GitHubCredentialError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": str(error)},
        ) from error

    saved = auth_store.upsert_installation(
        installation_id=inst.id,
        owner_user_id=current_user.user_id,
        account_login=inst.account_login,
        account_type=inst.account_type,
        status="suspended" if inst.suspended_at else "active",
        permissions=inst.permissions,
    )
    conn_status: ConnectionStatus = "connected" if saved.status == "active" else "revoked"
    return InstallCallbackResponse(
        installation_id=saved.installation_id,
        account_login=saved.account_login,
        status=saved.status,
        connection_status=conn_status,
        redirect_to=redirect_to,
    )


@router.get("/api/v1/auth/github/repositories", response_model=InstallationRepositoryListResponse)
def list_installation_repositories(
    current_user: AuthenticatedUser = Depends(get_current_user),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
    app_client: GitHubAppClient = Depends(get_github_app_client),
    cred_provider: GitHubCredentialProvider = Depends(get_credential_provider),
) -> InstallationRepositoryListResponse:
    installs = auth_store.list_user_installations(current_user.user_id, active_only=True)
    if not installs:
        conn = auth_store.get_user_connection(current_user.user_id)
        return InstallationRepositoryListResponse(
            items=(),
            connection_status=conn.status if conn is not None else "pending_installation",
        )
    items: list[InstallationRepositoryItem] = []
    seen_ids: set[int] = set()
    for inst in installs:
        try:
            token = cred_provider.get_token_for_repository(
                current_user.user_id,
                f"{inst.account_login}/placeholder",
                required=True,
            )
            if not token:
                continue
            for repo in app_client.list_installation_repositories(token):
                if repo.id not in seen_ids:
                    seen_ids.add(repo.id)
                    items.append(
                        InstallationRepositoryItem(
                            id=repo.id,
                            full_name=repo.full_name,
                            private=repo.private,
                            default_branch=repo.default_branch,
                            html_url=repo.html_url,
                            clone_url=repo.clone_url,
                        )
                    )
        except GitHubCredentialError as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"code": error.code, "message": str(error)},
            ) from error
    return InstallationRepositoryListResponse(items=tuple(items), connection_status="connected")


@router.post("/api/v1/auth/logout", status_code=status.HTTP_200_OK)
def logout(
    request: Request,
    response: Response,
    current_user: AuthenticatedUser = Depends(get_current_user),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
) -> dict[str, bool]:
    auth_cfg = _auth_cfg(request)
    cookie_val = request.cookies.get(auth_cfg.session_cookie_name)
    if cookie_val and auth_cfg.session_secret:
        payload = verify_session_token(cookie_val, auth_cfg.session_secret)
        if payload and isinstance(payload.get("sid"), str):
            auth_store.revoke_session(payload["sid"])
    response.delete_cookie(key=auth_cfg.session_cookie_name, path="/")
    return {"logged_out": True}


@router.post("/api/v1/auth/github/disconnect", status_code=status.HTTP_200_OK)
def disconnect_github(
    current_user: AuthenticatedUser = Depends(get_current_user),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
) -> dict[str, str]:
    auth_store.disconnect_user(current_user.user_id)
    return {"connection_status": "disconnected"}


@router.post("/api/v1/webhooks/github", status_code=status.HTTP_200_OK)
async def github_webhook(
    request: Request,
    x_github_event: str | None = Header(default=None, alias="X-GitHub-Event"),
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    auth_store: SqliteAuthStore = Depends(get_auth_store),
) -> JSONResponse:
    app_cfg = _app_cfg(request)
    raw_body = await request.body()
    if not verify_github_webhook_signature(raw_body, x_hub_signature_256, app_cfg.webhook_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "invalid_webhook_signature", "message": "Invalid GitHub webhook signature."},
        )
    try:
        payload = json.loads(raw_body.decode("utf-8") or "{}")
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_webhook_payload", "message": "Malformed JSON payload."},
        ) from error

    if x_github_event == "installation":
        action = str(payload.get("action") or "")
        inst = payload.get("installation") if isinstance(payload.get("installation"), dict) else {}
        inst_id = inst.get("id")
        if isinstance(inst_id, int):
            if action == "deleted":
                auth_store.update_installation_status(inst_id, "removed")
            elif action == "suspend":
                auth_store.update_installation_status(inst_id, "suspended")
            elif action == "unsuspend":
                auth_store.update_installation_status(inst_id, "active")

    return JSONResponse({"received": True, "event": x_github_event or "unknown"})
