"""GitHub App OAuth, installation discovery, and per-user installation token provider."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import AuthSessionSettings, GitHubAppSettings, GitHubSettings
from app.core.crypto import sign_github_app_jwt
from app.models.auth import SqliteAuthStore


class GitHubCredentialError(RuntimeError):
    """Sanitized error raised when user-scoped GitHub credentials are unavailable or revoked."""

    def __init__(self, code: str, message: str, *, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class GitHubOAuthTokenResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    access_token: str
    token_type: str = "bearer"
    scope: str = ""
    refresh_token: str = ""
    expires_in: int | None = None


class GitHubUserIdentity(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    login: str
    name: str = ""
    avatar_url: str = ""


class GitHubInstallationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    account_login: str
    account_type: str = "User"
    permissions: dict[str, str] = Field(default_factory=dict)
    suspended_at: str | None = None


class GitHubInstallationRepo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    full_name: str
    private: bool
    default_branch: str = "main"
    html_url: str
    clone_url: str
    permissions: dict[str, bool] = Field(default_factory=dict)


class GitHubCredentialProvider(Protocol):
    """Resolves a short-lived GitHub token scoped to the owning user's installation."""

    def get_token_for_repository(
        self,
        owner_user_id: str | None,
        repository_full_name_or_url: str,
        *,
        required: bool = False,
    ) -> str | None: ...


class GitHubAppClient(Protocol):
    """Protocol for GitHub App OAuth and installation API operations."""

    def build_authorize_url(self, state: str, redirect_uri: str) -> str: ...
    def build_install_url(self, state: str | None = None) -> str: ...
    def exchange_code_for_token(self, code: str, redirect_uri: str) -> GitHubOAuthTokenResponse: ...
    def get_authenticated_user(self, user_access_token: str) -> GitHubUserIdentity: ...
    def list_user_installations(self, user_access_token: str) -> tuple[GitHubInstallationSummary, ...]: ...
    def get_installation(self, installation_id: int) -> GitHubInstallationSummary: ...
    def create_installation_access_token(self, installation_id: int) -> tuple[str, datetime]: ...
    def list_installation_repositories(self, installation_token: str) -> tuple[GitHubInstallationRepo, ...]: ...


class GitHubAppHttpClient:
    """HTTPS GitHub App client using official OAuth + installation access token endpoints."""

    def __init__(self, settings: GitHubAppSettings | None = None) -> None:
        self._settings = settings or GitHubAppSettings()

    def build_authorize_url(self, state: str, redirect_uri: str) -> str:
        if not self._settings.client_id:
            raise GitHubCredentialError(
                "github_app_unconfigured",
                "GITHUB_APP_CLIENT_ID is not configured on the backend.",
                status_code=503,
            )
        query = urlencode(
            {
                "client_id": self._settings.client_id,
                "redirect_uri": redirect_uri,
                "state": state,
            }
        )
        return f"{self._settings.github_web_base_url}/login/oauth/authorize?{query}"

    def build_install_url(self, state: str | None = None) -> str:
        if not self._settings.app_slug:
            raise GitHubCredentialError(
                "github_app_unconfigured",
                "GITHUB_APP_SLUG is not configured on the backend.",
                status_code=503,
            )
        base = f"{self._settings.github_web_base_url}/apps/{quote(self._settings.app_slug, safe='')}/installations/new"
        if state:
            return f"{base}?{urlencode({'state': state})}"
        return base

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> GitHubOAuthTokenResponse:
        if not self._settings.client_id or not self._settings.client_secret:
            raise GitHubCredentialError(
                "github_app_unconfigured",
                "GitHub App OAuth client credentials are not configured.",
                status_code=503,
            )
        payload = {
            "client_id": self._settings.client_id,
            "client_secret": self._settings.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
        }
        req = Request(
            f"{self._settings.github_web_base_url}/login/oauth/access_token",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "RepoFixer-GitHubApp",
            },
        )
        data = self._send_json(req, error_code="token_exchange_failed")
        token = str(data.get("access_token") or "").strip()
        if not token:
            err = str(data.get("error_description") or data.get("error") or "GitHub OAuth token exchange failed.")
            raise GitHubCredentialError("token_exchange_failed", err, status_code=401)
        expires_in = data.get("expires_in")
        return GitHubOAuthTokenResponse(
            access_token=token,
            token_type=str(data.get("token_type") or "bearer"),
            scope=str(data.get("scope") or ""),
            refresh_token=str(data.get("refresh_token") or ""),
            expires_in=int(expires_in) if isinstance(expires_in, int) else None,
        )

    def get_authenticated_user(self, user_access_token: str) -> GitHubUserIdentity:
        data = self._api_json("GET", "/user", token=user_access_token)
        if not isinstance(data, dict) or not isinstance(data.get("id"), int) or not data.get("login"):
            raise GitHubCredentialError("github_user_failed", "Failed to retrieve GitHub user identity.", status_code=502)
        return GitHubUserIdentity(
            id=int(data["id"]),
            login=str(data["login"]),
            name=str(data.get("name") or ""),
            avatar_url=str(data.get("avatar_url") or ""),
        )

    def list_user_installations(self, user_access_token: str) -> tuple[GitHubInstallationSummary, ...]:
        data = self._api_json("GET", "/user/installations", token=user_access_token)
        items = data.get("installations") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return ()
        return tuple(self._parse_installation(item) for item in items if isinstance(item, dict))

    def get_installation(self, installation_id: int) -> GitHubInstallationSummary:
        app_jwt = sign_github_app_jwt(self._settings.app_id, self._settings.resolved_private_key_pem())
        data = self._api_json("GET", f"/app/installations/{installation_id}", token=app_jwt)
        if not isinstance(data, dict) or not isinstance(data.get("id"), int):
            raise GitHubCredentialError("installation_not_found", "GitHub App installation was not found.", status_code=404)
        return self._parse_installation(data)

    def create_installation_access_token(self, installation_id: int) -> tuple[str, datetime]:
        app_jwt = sign_github_app_jwt(self._settings.app_id, self._settings.resolved_private_key_pem())
        data = self._api_json("POST", f"/app/installations/{installation_id}/access_tokens", token=app_jwt, body={})
        if not isinstance(data, dict) or not data.get("token"):
            raise GitHubCredentialError(
                "installation_token_failed",
                "Failed to mint GitHub App installation access token.",
                status_code=502,
            )
        expires_raw = str(data.get("expires_at") or "")
        try:
            expires_at = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
        except ValueError:
            expires_at = datetime.now(timezone.utc) + timedelta(minutes=50)
        return str(data["token"]), expires_at

    def list_installation_repositories(self, installation_token: str) -> tuple[GitHubInstallationRepo, ...]:
        data = self._api_json("GET", "/installation/repositories?per_page=100", token=installation_token)
        repos = data.get("repositories") if isinstance(data, dict) else None
        if not isinstance(repos, list):
            return ()
        results: list[GitHubInstallationRepo] = []
        for item in repos:
            if not isinstance(item, dict) or not item.get("full_name"):
                continue
            perms = item.get("permissions") if isinstance(item.get("permissions"), dict) else {}
            results.append(
                GitHubInstallationRepo(
                    id=int(item.get("id") or 0),
                    full_name=str(item["full_name"]),
                    private=bool(item.get("private", False)),
                    default_branch=str(item.get("default_branch") or "main"),
                    html_url=str(item.get("html_url") or f"https://github.com/{item['full_name']}"),
                    clone_url=str(item.get("clone_url") or f"https://github.com/{item['full_name']}.git"),
                    permissions={str(k): bool(v) for k, v in perms.items()},
                )
            )
        return tuple(results)

    @staticmethod
    def _parse_installation(item: dict[str, object]) -> GitHubInstallationSummary:
        account = item.get("account") if isinstance(item.get("account"), dict) else {}
        perms = item.get("permissions") if isinstance(item.get("permissions"), dict) else {}
        return GitHubInstallationSummary(
            id=int(item["id"]),  # type: ignore[arg-type]
            account_login=str(account.get("login") or ""),
            account_type=str(account.get("type") or "User"),
            permissions={str(k): str(v) for k, v in perms.items()},
            suspended_at=str(item["suspended_at"]) if item.get("suspended_at") else None,
        )

    def _api_json(
        self,
        method: str,
        path: str,
        *,
        token: str,
        body: dict[str, object] | None = None,
    ) -> dict[str, object]:
        req = Request(
            f"{self._settings.api_base_url}{path}",
            data=json.dumps(body).encode("utf-8") if body is not None else None,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "RepoFixer-GitHubApp",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Content-Type": "application/json"} if body is not None else {}),
            },
        )
        return self._send_json(req, error_code="github_api_error")

    def _send_json(self, req: Request, *, error_code: str) -> dict[str, object]:
        try:
            with urlopen(req, timeout=self._settings.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except HTTPError as err:
            if err.code in {401, 403, 404}:
                raise GitHubCredentialError(
                    error_code,
                    f"GitHub API rejected request with HTTP {err.code}.",
                    status_code=403 if err.code in {401, 403} else 404,
                ) from None
            raise GitHubCredentialError(error_code, f"GitHub API failed with HTTP {err.code}.", status_code=502) from None
        except (URLError, TimeoutError, json.JSONDecodeError) as err:
            raise GitHubCredentialError(error_code, f"GitHub API request failed: {type(err).__name__}", status_code=502) from None


def _extract_owner_from_repo(repo_full_name_or_url: str) -> str:
    raw = repo_full_name_or_url.strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        return parts[0].lower() if parts else ""
    parts = [p for p in raw.strip("/").split("/") if p]
    return parts[0].lower() if parts else ""


class UserGitHubCredentialProvider:
    """Resolves user-scoped installation tokens; blocks global fallback in production."""

    def __init__(
        self,
        *,
        auth_store: SqliteAuthStore,
        app_client: GitHubAppClient,
        auth_settings: AuthSessionSettings | None = None,
        github_settings: GitHubSettings | None = None,
    ) -> None:
        self._auth_store = auth_store
        self._app_client = app_client
        self._auth_settings = auth_settings or AuthSessionSettings()
        self._github_settings = github_settings or GitHubSettings()

    def get_token_for_repository(
        self,
        owner_user_id: str | None,
        repository_full_name_or_url: str,
        *,
        required: bool = False,
    ) -> str | None:
        # Explicit local developer mode only (strictly disabled in production)
        if owner_user_id is None or owner_user_id == self._auth_settings.legacy_dev_user_id:
            if not self._auth_settings.is_production and self._auth_settings.allow_global_github_token_fallback:
                fallback = os.environ.get(self._github_settings.token_env_var, "").strip()
                if fallback:
                    return fallback
            if self._auth_settings.is_production:
                if required:
                    raise GitHubCredentialError(
                        "global_token_disallowed",
                        "Production mode requires an authenticated user GitHub App installation.",
                        status_code=403,
                    )
                return None
            if owner_user_id is None:
                if required:
                    raise GitHubCredentialError(
                        "github_not_connected",
                        "Connect your GitHub account and install the RepoFixer App first.",
                        status_code=403,
                    )
                return None

        installations = self._auth_store.list_user_installations(owner_user_id)
        if not installations:
            if required:
                raise GitHubCredentialError(
                    "github_not_connected",
                    "No GitHub App installation is connected for this account.",
                    status_code=403,
                )
            return None

        active = [inst for inst in installations if inst.status == "active"]
        if not active:
            raise GitHubCredentialError(
                "installation_revoked",
                "Your GitHub App installation was removed or suspended. Reinstall the app to continue.",
                status_code=403,
            )

        target_owner = _extract_owner_from_repo(repository_full_name_or_url)
        chosen = next((inst for inst in active if inst.account_login.lower() == target_owner), active[0])
        cached = self._auth_store.get_cached_installation_token(chosen.installation_id, owner_user_id)
        if cached:
            return cached

        token, expires_at = self._app_client.create_installation_access_token(chosen.installation_id)
        self._auth_store.cache_installation_token(
            installation_id=chosen.installation_id,
            owner_user_id=owner_user_id,
            token=token,
            expires_at=expires_at,
        )
        return token
