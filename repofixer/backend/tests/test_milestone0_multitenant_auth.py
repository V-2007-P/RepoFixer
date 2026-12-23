"""Milestone 0 tests: per-user GitHub App OAuth, installation tokens, encryption, and multi-tenant isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.api.app import create_app
from app.core.config import (
    ApiSettings,
    ApprovalSettings,
    AuthSessionSettings,
    GitHubAppSettings,
    GitHubSettings,
    IndexingSettings,
)
from app.core.crypto import TokenCipher, sign_github_app_jwt
from app.integrations.github_app import (
    GitHubCredentialError,
    GitHubInstallationRepo,
    GitHubInstallationSummary,
    GitHubOAuthTokenResponse,
    GitHubUserIdentity,
    UserGitHubCredentialProvider,
)
from app.models.action_approval import SqliteActionApprovalStore
from app.models.approval import SqliteApprovalStore
from app.models.auth import SqliteAuthStore
from app.models.execution import SqliteExecutionStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SqliteRepositoryStore
from app.agents.models import IssueInput, PatchValidation, WorkflowResult, IssueAnalysis, FixPlan, PlannedChange, CandidatePatch, Evidence


def _generate_test_rsa_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


class _FakeGitHubAppClient:
    def __init__(self) -> None:
        self.users_by_code: dict[str, tuple[GitHubOAuthTokenResponse, GitHubUserIdentity, tuple[GitHubInstallationSummary, ...]]] = {}
        self.installations_by_id: dict[int, GitHubInstallationSummary] = {}
        self.repos_by_token: dict[str, tuple[GitHubInstallationRepo, ...]] = {}
        self.minted_tokens: list[tuple[int, str]] = []
        self.token_counter = 0

    def build_authorize_url(self, state: str, redirect_uri: str) -> str:
        return f"https://github.com/login/oauth/authorize?client_id=cid&state={state}&redirect_uri={redirect_uri}"

    def build_install_url(self, state: str | None = None) -> str:
        base = "https://github.com/apps/repofixer-test/installations/new"
        return f"{base}?state={state}" if state else base

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> GitHubOAuthTokenResponse:
        if code not in self.users_by_code:
            raise GitHubCredentialError("token_exchange_failed", "bad verification code", status_code=401)
        return self.users_by_code[code][0]

    def get_authenticated_user(self, user_access_token: str) -> GitHubUserIdentity:
        for tok, user, _ in self.users_by_code.values():
            if tok.access_token == user_access_token:
                return user
        raise GitHubCredentialError("github_user_failed", "bad token", status_code=401)

    def list_user_installations(self, user_access_token: str) -> tuple[GitHubInstallationSummary, ...]:
        for tok, _, installs in self.users_by_code.values():
            if tok.access_token == user_access_token:
                return installs
        return ()

    def get_installation(self, installation_id: int) -> GitHubInstallationSummary:
        if installation_id not in self.installations_by_id:
            raise GitHubCredentialError("installation_not_found", "not found", status_code=404)
        return self.installations_by_id[installation_id]

    def create_installation_access_token(self, installation_id: int) -> tuple[str, datetime]:
        self.token_counter += 1
        token = f"ghs_inst_{installation_id}_{self.token_counter}"
        self.minted_tokens.append((installation_id, token))
        return token, datetime.now(timezone.utc) + timedelta(minutes=50)

    def list_installation_repositories(self, installation_token: str) -> tuple[GitHubInstallationRepo, ...]:
        return self.repos_by_token.get(installation_token, ())


def _build_test_app(
    tmp_path: Path,
    *,
    environment: str = "development",
    allow_local_dev_auth: bool = True,
    allow_global_fallback: bool = False,
    webhook_secret: str = "whsec-test-123",
    rsa_pem: str | None = None,
):
    db_path = tmp_path / "repofixer.db"
    lock_path = tmp_path / "repofixer.lock"
    pem = rsa_pem or _generate_test_rsa_pem()
    auth_settings = AuthSessionSettings(
        environment=environment,  # type: ignore[arg-type]
        app_base_url="http://localhost:3000",
        session_secret="session-secret-32-bytes-minimum-1234",
        encryption_key="encryption-secret-32-bytes-minimum-1234",
        allow_local_dev_auth=allow_local_dev_auth,
        allow_global_github_token_fallback=allow_global_fallback,
    )
    gh_app_settings = GitHubAppSettings(
        app_id="12345",
        client_id="Iv1.testclient",
        client_secret="client-secret-super-secret",
        private_key_pem=pem,
        app_slug="repofixer-test",
        webhook_secret=webhook_secret,
        callback_url="http://localhost:3000/api/auth/github/callback",
        install_callback_url="http://localhost:3000/api/auth/github/install/callback",
    )
    app = create_app(
        api_settings=ApiSettings(),
        approval_settings=ApprovalSettings(db_path=db_path),
        indexing_settings=IndexingSettings(),
        auth_settings=auth_settings,
        github_app_settings=gh_app_settings,
        lock_path=lock_path,
        api_token="dev-operator-token",
        load_env=False,
    )
    fake_client = _FakeGitHubAppClient()
    app.state.github_app_client = fake_client
    app.state.github_credential_provider = UserGitHubCredentialProvider(
        auth_store=app.state.auth_store,
        app_client=fake_client,
        auth_settings=auth_settings,
        github_settings=GitHubSettings(),
    )
    return app, fake_client, db_path, pem


def _login_user(
    client: TestClient,
    fake_gh: _FakeGitHubAppClient,
    *,
    code: str,
    gh_id: int,
    login: str,
    installation_id: int | None = None,
    repos: tuple[GitHubInstallationRepo, ...] = (),
) -> str:
    installs: tuple[GitHubInstallationSummary, ...] = ()
    if installation_id is not None:
        inst = GitHubInstallationSummary(
            id=installation_id,
            account_login=login,
            account_type="User",
            permissions={"contents": "write", "pull_requests": "write", "metadata": "read"},
        )
        installs = (inst,)
        fake_gh.installations_by_id[installation_id] = inst
        fake_gh.repos_by_token[f"ghs_inst_{installation_id}_1"] = repos
    fake_gh.users_by_code[code] = (
        GitHubOAuthTokenResponse(
            access_token=f"ghu_secret_{login}",
            refresh_token=f"ghr_secret_{login}",
        ),
        GitHubUserIdentity(id=gh_id, login=login, name=f"User {login}"),
        installs,
    )
    start = client.get("/api/v1/auth/github/start?redirect_to=/repositories")
    assert start.status_code == 200
    auth_url = start.json()["authorize_url"]
    state = auth_url.split("state=")[1].split("&")[0]
    cb = client.get(f"/api/v1/auth/github/callback?code={code}&state={state}")
    assert cb.status_code == 200, cb.text
    return cb.json()["csrf_token"]


def test_1_2_3_oauth_start_callback_state_replay_and_failure(tmp_path: Path) -> None:
    app, fake_gh, db_path, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. Start + valid callback
        start = client.get("/api/v1/auth/github/start?redirect_to=/repositories")
        assert start.status_code == 200
        state = start.json()["authorize_url"].split("state=")[1].split("&")[0]

        fake_gh.users_by_code["code-alice"] = (
            GitHubOAuthTokenResponse(access_token="ghu_alice_secret", refresh_token="ghr_alice_secret"),
            GitHubUserIdentity(id=101, login="alice", name="Alice"),
            (),
        )
        cb = client.get(f"/api/v1/auth/github/callback?code=code-alice&state={state}")
        assert cb.status_code == 200
        body = cb.json()
        assert body["authenticated"] is True
        assert body["github_login"] == "alice"
        assert body["connection_status"] == "pending_installation"

        # 2. Replay same state -> rejected
        replay = client.get(f"/api/v1/auth/github/callback?code=code-alice&state={state}")
        assert replay.status_code == 400
        assert replay.json()["detail"]["code"] == "invalid_oauth_state"

        # Invalid state -> rejected
        invalid = client.get("/api/v1/auth/github/callback?code=code-alice&state=bogus")
        assert invalid.status_code == 400

        # Expired state -> rejected
        exp_state = app.state.auth_store.create_oauth_state(purpose="oauth_login", ttl_seconds=-10)
        expired = client.get(f"/api/v1/auth/github/callback?code=code-alice&state={exp_state}")
        assert expired.status_code == 400

        # 3. Declined / failed callback
        declined = client.get("/api/v1/auth/github/callback?error=access_denied")
        assert declined.status_code == 401

        # 10. Secrets never stored in plaintext in SQLite and never returned by /auth/me
        me = client.get("/api/v1/auth/me")
        assert me.status_code == 200
        me_text = json.dumps(me.json())
        assert "ghu_alice_secret" not in me_text
        assert "ghr_alice_secret" not in me_text
        assert "client-secret-super-secret" not in me_text

        conn = sqlite3.connect(db_path)
        raw_rows = conn.execute("SELECT encrypted_access_token, encrypted_refresh_token FROM github_user_connections").fetchall()
        assert len(raw_rows) == 1
        assert "ghu_alice_secret" not in raw_rows[0][0]
        assert raw_rows[0][0].startswith("v1:")


def test_4_5_installation_association_and_scoped_repo_discovery(tmp_path: Path) -> None:
    app, fake_gh, _, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        csrf = _login_user(client, fake_gh, code="c1", gh_id=201, login="alice")
        inst_start = client.get("/api/v1/auth/github/install?redirect_to=/repositories")
        assert inst_start.status_code == 200
        inst_state = inst_start.json()["install_url"].split("state=")[1]

        fake_gh.installations_by_id[9001] = GitHubInstallationSummary(
            id=9001,
            account_login="alice",
            account_type="User",
            permissions={"contents": "write", "pull_requests": "write"},
        )
        fake_gh.repos_by_token["ghs_inst_9001_1"] = (
            GitHubInstallationRepo(
                id=1,
                full_name="alice/private-app",
                private=True,
                default_branch="main",
                html_url="https://github.com/alice/private-app",
                clone_url="https://github.com/alice/private-app.git",
            ),
        )
        cb = client.get(f"/api/v1/auth/github/install/callback?installation_id=9001&setup_action=install&state={inst_state}")
        assert cb.status_code == 200
        assert cb.json()["connection_status"] == "connected"

        repos = client.get("/api/v1/auth/github/repositories")
        assert repos.status_code == 200
        assert [r["full_name"] for r in repos.json()["items"]] == ["alice/private-app"]

        # CSRF check on mutating call
        bad_csrf = client.post("/api/v1/auth/github/disconnect")
        assert bad_csrf.status_code == 403
        ok_disc = client.post("/api/v1/auth/github/disconnect", headers={"X-CSRF-Token": csrf})
        assert ok_disc.status_code == 200


def test_6_7_multi_tenant_isolation_for_repos_runs_and_approvals(tmp_path: Path) -> None:
    app, fake_gh, _, _ = _build_test_app(tmp_path)
    repo_store: SqliteRepositoryStore = app.state.repository_store
    run_store: SqlitePatchRunStore = app.state.patch_run_store
    action_store = SqliteActionApprovalStore(repo_store._db_path)

    with TestClient(app) as client_a, TestClient(app) as client_b:
        csrf_a = _login_user(client_a, fake_gh, code="ca", gh_id=301, login="alice", installation_id=501)
        csrf_b = _login_user(client_b, fake_gh, code="cb", gh_id=302, login="bob", installation_id=502)

        # Both connect the same public repository URL -> separate isolated tenant records
        reg_a = client_a.post(
            "/api/v1/repositories",
            headers={"X-CSRF-Token": csrf_a},
            json={"repository_url": "https://github.com/octocat/Hello-World", "auto_index": False},
        )
        assert reg_a.status_code == 201
        repo_a_id = reg_a.json()["repository_id"]

        reg_b = client_b.post(
            "/api/v1/repositories",
            headers={"X-CSRF-Token": csrf_b},
            json={"repository_url": "https://github.com/octocat/Hello-World", "auto_index": False},
        )
        assert reg_b.status_code == 201
        repo_b_id = reg_b.json()["repository_id"]
        assert repo_a_id != repo_b_id

        # Cross-tenant repository access blocked (404)
        assert client_b.get(f"/api/v1/repositories/{repo_a_id}").status_code == 404
        assert client_a.get(f"/api/v1/repositories/{repo_b_id}").status_code == 404
        assert [r["repository_id"] for r in client_a.get("/api/v1/repositories").json()["items"]] == [repo_a_id]
        assert [r["repository_id"] for r in client_b.get("/api/v1/repositories").json()["items"]] == [repo_b_id]

        # Seed a run & action approval for Alice
        alice_id = client_a.get("/api/v1/auth/me").json()["user_id"]
        run_a, _ = run_store.enqueue_run(
            repository_id=uuid4() if False else reg_a.json()["repository_id"] and __import__("uuid").UUID(repo_a_id),
            commit_sha="a" * 40,
            issue=IssueInput(title="Fix bug", description="Fix it"),
            max_pending_runs=10,
            owner_user_id=alice_id,
        )
        aa_req, _ = app.state.action_approval_service.request_action(
            repository_id=__import__("uuid").UUID(repo_a_id),
            execution_context_id="ctx-alice",
            commit_sha="a" * 40,
            action_type="external_network",
            requested_action="PyPI",
            purpose="Test",
            network_targets=("pypi.org:443",),
        )

        # Bob cannot see or mutate Alice's run, review, or action approval
        assert client_b.get(f"/api/v1/runs/{run_a.run_id}").status_code == 404
        assert client_b.get(f"/api/v1/runs/{run_a.run_id}/review").status_code == 404
        assert client_b.post(f"/api/v1/runs/{run_a.run_id}/execute", headers={"X-CSRF-Token": csrf_b}).status_code == 404
        assert [r["run_id"] for r in client_b.get("/api/v1/runs").json()["items"]] == []
        assert client_b.get("/api/v1/action-approvals").json()["items"] == []
        assert client_b.get(f"/api/v1/action-approvals/{aa_req.action_approval_id}").status_code == 404
        assert client_b.post(
            f"/api/v1/action-approvals/{aa_req.action_approval_id}/decision",
            headers={"X-CSRF-Token": csrf_b},
            json={"decision": "approved", "reason": "hijack"},
        ).status_code == 404


def test_8_9_webhook_revocation_and_expired_token_refresh(tmp_path: Path) -> None:
    pem = _generate_test_rsa_pem()
    app, fake_gh, _, _ = _build_test_app(tmp_path, rsa_pem=pem, webhook_secret="whsec-123")
    # Verify GitHub App JWT signing works with RS256
    jwt_token = sign_github_app_jwt("12345", pem)
    assert len(jwt_token.split(".")) == 3

    with TestClient(app) as client:
        _login_user(client, fake_gh, code="c1", gh_id=401, login="alice", installation_id=777)
        uid = client.get("/api/v1/auth/me").json()["user_id"]
        cred: UserGitHubCredentialProvider = app.state.github_credential_provider

        # First call mints token #1
        tok1 = cred.get_token_for_repository(uid, "alice/repo", required=True)
        assert tok1 == "ghs_inst_777_1"
        # Cached hit does not mint again
        assert cred.get_token_for_repository(uid, "alice/repo", required=True) == "ghs_inst_777_1"
        assert len(fake_gh.minted_tokens) == 1

        # 9. Force expired token in cache -> refreshes automatically
        app.state.auth_store.cache_installation_token(
            installation_id=777,
            owner_user_id=uid,
            token="ghs_old_expired",
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=10),
        )
        tok2 = cred.get_token_for_repository(uid, "alice/repo", required=True)
        assert tok2 == "ghs_inst_777_2"
        assert len(fake_gh.minted_tokens) == 2

        # 8. Webhook installation deleted -> revokes installation & blocks token access
        payload = json.dumps({"action": "deleted", "installation": {"id": 777}}).encode("utf-8")
        sig = "sha256=" + hmac.new(b"whsec-123", payload, hashlib.sha256).hexdigest()
        wh = client.post(
            "/api/v1/webhooks/github",
            content=payload,
            headers={"X-GitHub-Event": "installation", "X-Hub-Signature-256": sig},
        )
        assert wh.status_code == 200
        assert client.get("/api/v1/auth/me").json()["connection_status"] == "revoked"
        try:
            cred.get_token_for_repository(uid, "alice/repo", required=True)
            raise AssertionError("Expected GitHubCredentialError after revocation")
        except GitHubCredentialError as err:
            assert err.code == "installation_revoked"


def test_11_12_production_rejects_global_fallback_and_dev_mode_works(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_global_should_never_leak")

    # 11. Production mode rejects static bearer token and global GITHUB_TOKEN fallback
    prod_app, _, _, _ = _build_test_app(
        tmp_path / "prod",
        environment="production",
        allow_local_dev_auth=False,
        allow_global_fallback=False,
    )
    with TestClient(prod_app) as prod_client:
        assert prod_client.get("/api/v1/repositories", headers={"Authorization": "Bearer dev-operator-token"}).status_code == 401
        cred: UserGitHubCredentialProvider = prod_app.state.github_credential_provider
        try:
            cred.get_token_for_repository(None, "octocat/Hello-World", required=True)
            raise AssertionError("Production must disallow global fallback")
        except GitHubCredentialError as err:
            assert err.code == "global_token_disallowed"

    # 12. Explicit local developer mode continues working
    dev_app, _, _, _ = _build_test_app(
        tmp_path / "dev",
        environment="development",
        allow_local_dev_auth=True,
        allow_global_fallback=True,
    )
    with TestClient(dev_app) as dev_client:
        res = dev_client.get("/api/v1/repositories", headers={"Authorization": "Bearer dev-operator-token"})
        assert res.status_code == 200


def test_14_legacy_sqlite_migration_preserves_and_isolates_records(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Create pre-M0 legacy database without owner_user_id
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE repositories (
            repository_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL UNIQUE,
            canonical_url TEXT NOT NULL,
            status TEXT NOT NULL,
            current_commit_sha TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    legacy_id = str(uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    legacy_payload = json.dumps(
        {
            "repository_id": legacy_id,
            "full_name": "legacy/repo",
            "canonical_url": "https://github.com/legacy/repo.git",
            "status": "ready",
            "current_commit_sha": "b" * 40,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
    )
    conn.execute(
        "INSERT INTO repositories VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (legacy_id, "legacy/repo", "https://github.com/legacy/repo.git", "ready", "b" * 40, now_iso, now_iso, legacy_payload),
    )
    conn.commit()
    conn.close()

    # Open via SqliteRepositoryStore -> migrates schema and preserves legacy row
    store = SqliteRepositoryStore(db_path)
    all_legacy = store.list_repositories(owner_user_id="local-dev-operator", include_legacy=True)
    assert [str(r.repository_id) for r in all_legacy] == [legacy_id]

    # Newly authenticated GitHub user must NEVER see legacy records
    assert store.list_repositories(owner_user_id="github-user-1", include_legacy=False) == ()
    assert store.get_repository(__import__("uuid").UUID(legacy_id), owner_user_id="github-user-1", include_legacy=False) is None

    # TokenCipher round-trip sanity check
    cipher = TokenCipher("test-encryption-secret")
    enc = cipher.encrypt("ghs_secret_token", associated_data="u1")
    assert enc != "ghs_secret_token"
    assert cipher.decrypt(enc, associated_data="u1") == "ghs_secret_token"


def test_15_orphaned_and_cross_tenant_runs_excluded_from_list(tmp_path: Path) -> None:
    from app.agents.models import IssueInput

    db_path = tmp_path / "orphan_runs.db"
    repo_store = SqliteRepositoryStore(db_path)
    run_store = SqlitePatchRunStore(db_path)

    repo_a, _ = repo_store.register_repository(
        full_name="owner-a/repo-a",
        canonical_url="https://github.com/owner-a/repo-a.git",
        owner_user_id="user-a",
    )
    repo_b, _ = repo_store.register_repository(
        full_name="owner-b/repo-b",
        canonical_url="https://github.com/owner-b/repo-b.git",
        owner_user_id="user-b",
    )
    deleted_repo_id = uuid4()

    run_a, _ = run_store.enqueue_run(
        repository_id=repo_a.repository_id,
        commit_sha="a" * 40,
        issue=IssueInput(title="Issue A", description="Desc A", repository_id=str(repo_a.repository_id)),
        max_pending_runs=10,
        owner_user_id="user-a",
    )
    run_store.enqueue_run(
        repository_id=repo_b.repository_id,
        commit_sha="b" * 40,
        issue=IssueInput(title="Issue B", description="Desc B", repository_id=str(repo_b.repository_id)),
        max_pending_runs=10,
        owner_user_id="user-b",
    )
    # Orphaned run whose repository_id is absent from repositories table
    run_store.enqueue_run(
        repository_id=deleted_repo_id,
        commit_sha="c" * 40,
        issue=IssueInput(title="Orphaned Issue", description="Orphaned Desc", repository_id=str(deleted_repo_id)),
        max_pending_runs=10,
        owner_user_id=None,
    )

    user_a_runs = run_store.list_runs(owner_user_id="user-a", include_legacy=False)
    assert [r.run_id for r in user_a_runs] == [run_a.run_id]

    dev_runs = run_store.list_runs(owner_user_id="local-dev-operator", include_legacy=True)
    assert all(r.repository_id != deleted_repo_id for r in dev_runs)


def test_16_auth_session_settings_canonical_env_and_production_validation(
    monkeypatch: object,
) -> None:
    import pytest
    # Development mode allows empty secrets for local bearer dev mode
    monkeypatch.delenv("REPOFIXER_ENV", raising=False)
    monkeypatch.delenv("APP_SESSION_SECRET", raising=False)
    monkeypatch.delenv("APP_ENCRYPTION_KEY", raising=False)
    dev_cfg = AuthSessionSettings()
    assert dev_cfg.is_production is False
    assert dev_cfg.session_secret == ""
    assert dev_cfg.encryption_key == ""

    # Canonical env vars APP_SESSION_SECRET & APP_ENCRYPTION_KEY are read
    secret_a = "a" * 32
    secret_b = "b" * 32
    monkeypatch.setenv("APP_SESSION_SECRET", secret_a)
    monkeypatch.setenv("APP_ENCRYPTION_KEY", secret_b)
    monkeypatch.setenv("REPOFIXER_ENV", "production")
    prod_cfg = AuthSessionSettings()
    assert prod_cfg.is_production is True
    assert prod_cfg.session_secret == secret_a
    assert prod_cfg.encryption_key == secret_b

    # Missing, short, or placeholder secrets must fail safely in production without leaking secret values
    monkeypatch.setenv("APP_SESSION_SECRET", "short-secret-value")
    with pytest.raises(ValueError, match="APP_SESSION_SECRET must be at least 32 bytes") as exc_short:
        AuthSessionSettings()
    assert "short-secret-value" not in str(exc_short.value)

    monkeypatch.setenv("APP_SESSION_SECRET", secret_a)
    monkeypatch.setenv("APP_ENCRYPTION_KEY", "replace-with-32-byte-random-encryption-key")
    with pytest.raises(ValueError, match="APP_ENCRYPTION_KEY must not use a placeholder"):
        AuthSessionSettings()

    monkeypatch.delenv("APP_ENCRYPTION_KEY", raising=False)
    with pytest.raises(ValueError, match="APP_ENCRYPTION_KEY is required"):
        AuthSessionSettings()


def test_17_csrf_and_publication_retry_with_session_cookie(tmp_path: Path) -> None:
    from app.agents.models import (
        CandidatePatch,
        FixPlan,
        IssueAnalysis,
        IssueInput,
        PatchValidation,
        PlannedChange,
        WorkflowResult,
    )
    from app.agents.publication_workflow import PublicationResult
    from app.execution.models import FinalExecutionReport
    from app.models.approval import PublicationState, PullRequestRecord

    app, fake_gh, _db, _pem = _build_test_app(tmp_path)
    with TestClient(app) as client:
        csrf_tok = _login_user(
            client,
            fake_gh,
            code="code-csrf",
            gh_id=501,
            login="carol",
            installation_id=7001,
        )
        repo_store: SqliteRepositoryStore = app.state.repository_store
        run_store: SqlitePatchRunStore = app.state.patch_run_store
        exec_store = app.state.review_coordinator._executions
        approval_store = app.state.review_coordinator._approval_store
        me = client.get("/api/v1/auth/me").json()
        user_id = me["user_id"]

        reg, _ = repo_store.register_repository(
            full_name="carol/demo",
            canonical_url="https://github.com/carol/demo.git",
            owner_user_id=user_id,
        )
        commit_sha = "a" * 40
        with sqlite3.connect(_db) as conn:
            row = conn.execute(
                "SELECT payload_json FROM repositories WHERE repository_id = ?",
                (str(reg.repository_id),),
            ).fetchone()
            repo_payload = json.loads(row[0])
            repo_payload["status"] = "ready"
            repo_payload["current_commit_sha"] = commit_sha
            conn.execute(
                "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
                (commit_sha, json.dumps(repo_payload), str(reg.repository_id)),
            )
        diff = "diff --git a/util.py b/util.py\n--- a/util.py\n+++ b/util.py\n@@ -1,1 +1,1 @@\n-x=1\n+x=2\n"
        run, _ = run_store.enqueue_run(
            repository_id=reg.repository_id,
            commit_sha=commit_sha,
            issue=IssueInput(
                title="Fix x",
                description="Fix x",
                labels=(),
                issue_url=None,
                repository_id=str(reg.repository_id),
            ),
            max_pending_runs=10,
            owner_user_id=user_id,
        )
        run_store.claim_run(run.run_id)
        wf = WorkflowResult(
            status="success",
            issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix x", category="bug"),
            plan=FixPlan(
                proposed_change="Fix x",
                changes=(PlannedChange(path="util.py", change_type="modify", symbol_name="x", reason="fix"),),
            ),
            patch=CandidatePatch(unified_diff=diff, rationale="fix", citations=("util.py",)),
            validation=PatchValidation(valid=True, changed_paths=("util.py",)),
            attempts=1,
        )
        run_store.complete_run(run.run_id, wf)

        patch_sha = __import__("hashlib").sha256(diff.encode()).hexdigest()
        exec_store.claim_execution(
            run_id=run.run_id,
            repository_id=reg.repository_id,
            commit_sha=commit_sha,
            patch_sha256=patch_sha,
        )
        exec_store.complete_execution(
            run.run_id,
            FinalExecutionReport(
                patch_id="p1",
                attempt=1,
                final_status="success",
                repository_id=str(reg.repository_id),
                expected_commit_sha=commit_sha,
                patch_sha256=patch_sha,
                patch_application_status="applied",
                execution_status="passed",
                final_patch=wf.patch,
                cleanup_status="cleaned",
                duration_seconds=0.1,
                resource_limits={"memory": "512m"},
            ),
        )

        pub_calls = 0

        class _FakePubWorkflow:
            def run(self, **kwargs):  # type: ignore[no-untyped-def]
                nonlocal pub_calls
                pub_calls += 1
                approval_id = kwargs["approval_id"]
                state = PublicationState(
                    approval_id=approval_id,
                    status="completed",
                    completed_steps=(
                        "approval_verified",
                        "branch_created",
                        "patch_applied",
                        "commit_created",
                        "branch_pushed",
                        "remote_verified",
                        "pull_request_created",
                    ),
                    branch_name="repofixer/run-demo",
                    commit_sha="b" * 40,
                    remote_sha="b" * 40,
                    pull_request=PullRequestRecord(
                        pr_number=1,
                        pr_url="https://github.com/carol/demo/pull/1",
                        head_branch="repofixer/run-demo",
                        base_branch="main",
                        commit_sha="b" * 40,
                        created=True,
                    ),
                    updated_at=datetime.now(timezone.utc),
                )
                approval_store.save_publication(state)
                return PublicationResult(
                    status="published",
                    approval=approval_store.get_approval(approval_id),  # type: ignore[arg-type]
                    publication=state,
                    pull_request=state.pull_request,
                )

        app.state.review_coordinator._publication_workflow_factory = lambda *a, **kw: _FakePubWorkflow()
        app.state.review_coordinator._ingestion = __import__("types").SimpleNamespace(
            ingest=lambda req, **kw: __import__("types").SimpleNamespace(
                workspace_path=tmp_path,
                resolved_commit_sha=commit_sha,
                branch="main",
            ),
            cleanup=lambda rec: True,
        )

        # Approve M5 with valid CSRF
        app_res = client.post(
            f"/api/v1/runs/{run.run_id}/approval",
            json={
                "decision": "approved",
                "comment": "ok",
                "expected_patch_sha256": patch_sha,
                "expected_base_commit_sha": commit_sha,
            },
            headers={"X-CSRF-Token": csrf_tok},
        )
        assert app_res.status_code == 200, app_res.text
        approval_id = app_res.json()["approval_id"]

        pub_body = {
            "expected_approval_id": approval_id,
            "expected_patch_sha256": patch_sha,
            "expected_base_commit_sha": commit_sha,
        }

        # 1. Missing CSRF header -> 403 csrf_invalid
        r_missing = client.post(f"/api/v1/runs/{run.run_id}/publish", json=pub_body)
        assert r_missing.status_code == 403
        assert r_missing.json()["detail"]["code"] == "csrf_invalid"

        # 2. Invalid CSRF header -> 403 csrf_invalid
        r_invalid = client.post(
            f"/api/v1/runs/{run.run_id}/publish",
            json=pub_body,
            headers={"X-CSRF-Token": "wrong-csrf-token"},
        )
        assert r_invalid.status_code == 403
        assert r_invalid.json()["detail"]["code"] == "csrf_invalid"

        # 3. Valid CSRF header -> 200 completed
        r_ok = client.post(
            f"/api/v1/runs/{run.run_id}/publish",
            json=pub_body,
            headers={"X-CSRF-Token": csrf_tok},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["pull_request_url"] == "https://github.com/carol/demo/pull/1"

        # 4. Retry with valid CSRF returns same PR without duplicate publication
        r_retry = client.post(
            f"/api/v1/runs/{run.run_id}/publish",
            json=pub_body,
            headers={"X-CSRF-Token": csrf_tok},
        )
        assert r_retry.status_code == 200
        assert r_retry.json()["pull_request_url"] == "https://github.com/carol/demo/pull/1"
        assert pub_calls == 1

        # 5. Revoked/expired session even with CSRF token -> 401 unauthorized
        client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf_tok})
        r_expired = client.post(
            f"/api/v1/runs/{run.run_id}/publish",
            json=pub_body,
            headers={"X-CSRF-Token": csrf_tok},
        )
        assert r_expired.status_code == 401
