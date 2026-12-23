# RepoFixer GitHub App & Multi-Tenant Deployment Guide

This guide describes the one-time GitHub App setup performed by the RepoFixer application owner so that every end user can connect their own GitHub account and authorize only their selected repositories.

## 1. Register the GitHub App (One-Time Owner Setup)

In GitHub (**Settings → Developer settings → GitHub Apps → New GitHub App**):

1. **GitHub App name:** e.g. `RepoFixer` (or your deployment's unique slug).
2. **Homepage URL:** Your `APP_BASE_URL` (e.g. `http://localhost:3000` locally, `https://app.example.com` in production).
3. **Callback URL:**
   - Local: `http://localhost:3000/api/auth/github/callback`
   - Production: `https://app.example.com/api/auth/github/callback`
4. **Setup URL (optional):**
   - Local: `http://localhost:3000/api/auth/github/install/callback`
   - Production: `https://app.example.com/api/auth/github/install/callback`
   - Check **Request user authorization (OAuth) during installation** and **Redirect on update**.
5. **Webhook:**
   - Webhook URL: `https://api.example.com/api/v1/webhooks/github`
   - Generate a strong **Webhook secret** (`GITHUB_APP_WEBHOOK_SECRET`).
   - Subscribe to events: **Installation** and **Installation repositories**.
6. **Least-Privilege Repository Permissions:**
   - **Metadata:** Read-only (required by GitHub Apps)
   - **Contents:** Read & write (required for cloning and M5 branch push after human approval)
   - **Issues:** Read-only (for Issue-to-Patch context)
   - **Pull requests:** Read & write (for PR Review reading and M5 PR creation / review posting after human approval)
7. **Generate a Client Secret** (`GITHUB_APP_CLIENT_SECRET`) and **Generate a Private Key** (`GITHUB_APP_PRIVATE_KEY`, PEM format with newlines escaped as `\n` if stored on one line in `.env`).

## 2. Environment Configuration

Copy `.env.example` into `repofixer/backend/.env` and fill in:
- `APP_SESSION_SECRET` (random >= 32-byte secret for HMAC-SHA256 session cookies)
- `APP_ENCRYPTION_KEY` (random >= 32-byte secret for AES-256-GCM token encryption in SQLite)
- `GITHUB_APP_ID`, `GITHUB_APP_CLIENT_ID`, `GITHUB_APP_CLIENT_SECRET`, `GITHUB_APP_PRIVATE_KEY`, `GITHUB_APP_SLUG`, `GITHUB_APP_WEBHOOK_SECRET`
- `GITHUB_APP_CALLBACK_URL`, `GITHUB_APP_INSTALL_CALLBACK_URL`, `APP_BASE_URL`

### Production Hardening Checklist
- Set `REPOFIXER_ENV=production`.
- Set `APP_BASE_URL=https://your-domain` (enables `Secure` flag on `repofixer_session` `HttpOnly` cookies).
- `ALLOW_LOCAL_DEV_AUTH` and `ALLOW_GLOBAL_GITHUB_TOKEN_FALLBACK` are **automatically disabled** when `REPOFIXER_ENV=production`.
- Never set a shared personal `GITHUB_TOKEN` in production.

## 3. Legacy Single-User SQLite Data Migration

When upgrading an existing single-user `repofixer.db`:
- `SqliteRepositoryStore`, `SqlitePatchRunStore`, `SqliteExecutionStore`, `SqliteApprovalStore`, and `SqliteActionApprovalStore` automatically add `owner_user_id TEXT` via safe SQLite migrations without deleting any rows.
- Existing pre-migration rows keep `owner_user_id = NULL`.
- **Isolation guarantee:** GitHub-authenticated users (`auth_method="session"`) can **never** view or access `owner_user_id IS NULL` legacy rows.
- Legacy rows remain accessible only in explicit local developer mode (`ALLOW_LOCAL_DEV_AUTH=true` with `REPOFIXER_API_TOKEN` when `REPOFIXER_ENV != production`).

## 4. Performing a Real End-User Connection Test

1. Start Qdrant (`docker start tryai-qdrant-1`), the FastAPI backend (`uvicorn app.api.app:create_app --factory --host 127.0.0.1 --port 8001`), and the Next.js frontend (`npm run dev`).
2. Open `http://localhost:3000/repositories` in **Browser Profile A** and click **Connect GitHub**.
3. Authorize with GitHub Account A and install the RepoFixer App on **Repository X** only.
4. Verify `@accountA` appears as **Connected**, and only Repository X appears under **Authorized Installation Repositories**. Connect & index Repository X.
5. Open `http://localhost:3000/repositories` in **Browser Profile B** (incognito), click **Connect GitHub**, authorize with GitHub Account B, and install on **Repository Y** only.
6. Verify Account B sees **only** Repository Y (never Account A's Repository X, runs, or approvals), and verify direct API requests from Profile B to Profile A's `repository_id` or `run_id` return `404`.
7. Click **Disconnect** (or uninstall the App on GitHub) and confirm status transitions to `disconnected` / `revoked` and subsequent operations are blocked.
