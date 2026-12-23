# RepoFixer

RepoFixer is a human-in-the-loop, security-hardened GitHub issue-to-patch system for Python repositories. Given a public GitHub repository URL and an issue description, it ingests and indexes the codebase, retrieves grounded code evidence, plans and generates a candidate patch, provisions third-party dependencies through an isolated hybrid pipeline, runs tests inside an offline Docker sandbox, and requires explicit hash-bound human approval before pushing a branch or opening a pull request.

## Problem Statement

Autonomous coding agents frequently fail in real-world repositories for three reasons:
1. **Ungrounded edits** without structured AST/symbol retrieval.
2. **Unsafe or broken dependency resolution** (either executing untrusted `setup.py` / arbitrary network calls or failing offline when PyPI packages are missing).
3. **Unchecked repository writes** without deterministic diff validation, isolated test verification, and explicit human sign-off.

RepoFixer addresses these with strict stage separation: untrusted repository code and AI-generated patches never run on the host or with network/credential access.

## Features

- **M1 Repository Ingestion & AST Parsing:** Clones public HTTPS GitHub repositories into internal APFS workspaces, applies `.gitignore` rules, and parses Python modules, imports, and symbols via `ast`.
- **M2 Hybrid Retrieval (Qdrant + BM25):** Indexes symbol-level chunks into Qdrant (with optional Gemini embeddings behind explicit opt-in and local secret screening) combined with dependency-free BM25 lexical search and reciprocal-rank fusion.
- **M3 Grounded Agentic Patch Generation:** LangGraph pipeline (`issue analysis -> retrieval -> context analysis -> fix planning -> patch generation -> structural diff validation`) with bounded self-correction.
- **M4 Hybrid Dependency Provisioning & Hardened Docker Execution:**
  - **Cache & Local Wheelhouse:** Checks validated environment cache and optional offline wheelhouse first.
  - **M2 Restricted Downloader:** When `ALLOW_DEPENDENCY_NETWORK_PROVISIONING=true`, downloads binary wheels (`pip download --only-binary=:all:`) inside an ephemeral `--internal` Docker network routed through a PyPI-only (`pypi.org`, `files.pythonhosted.org:443`) egress allowlisting proxy, with zero repo or credential mounts.
  - **M3 Independent Verification & Offline Install:** Verifies SHA-256 hashes, PEP 427 metadata, ABI/platform tags, ZIP entry safety, and transitive completeness, persists a digest-signed `DependencyResolutionRecord`, and installs offline (`--network none`, `--require-hashes`, `--no-deps`).
  - **Static `pytest11` Plugin Discovery:** Statically parses `pyproject.toml` / `setup.cfg` for `pytest11` entry points and mounts read-only `.dist-info` metadata without executing `setup.py` or build backends.
  - **M4 Offline Test Runner:** Executes allowlisted `pytest` / `unittest` commands in a `--network none`, `--read-only`, `--cap-drop ALL`, non-root (`65534:65534`) Docker container.
- **M5 Human Approval & Idempotent GitHub Publication:** Binds approval to exact `repository_id`, `base_commit_sha`, and `patch_sha256`; creates a deterministic branch via ephemeral `GIT_ASKPASS` (no force-push); recovers from PR timeouts and concurrent requests.
- **M6 Web Workspace (Next.js):** Provides `/repositories`, `/runs`, `/reviews`, and `/analytics` routes proxying to FastAPI via server-side bearer authentication.

## Architecture Overview

```text
Next.js Frontend (:3000)  <-- HTTP /api/* -->  FastAPI Backend (:8000)
                                                       |
    +--------------------------------------------------+--------------------------------------------------+
    |                      |                           |                          |                       |
Ingestion & AST      Hybrid RAG (Qdrant + BM25)   LangGraph Agents     Hybrid Provisioning + M4     M5 Approval &
(Internal APFS)      (Repo+Commit Filtered)       (Gemini / Fake)      (M2 -> M3 -> --network none) GitHub PR (ASKPASS)
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), and [DECISIONS.md](DECISIONS.md) for detailed boundaries and design decisions.

## Tech Stack

- **Backend:** Python 3.12+ (tested on 3.13.3), FastAPI, Pydantic v2, LangGraph, SQLite (WAL mode), Google Gen AI SDK (`google-genai`).
- **Vector Store & Containers:** Qdrant (`qdrant/qdrant:v1.16.2` via Docker Compose), Docker Engine (hardened `python:3.12-slim` pinned by SHA-256 digest).
- **Frontend:** Next.js 15, React 19, TypeScript, Tailwind CSS v4, ESLint.

## Installation & Setup

### Prerequisites
- macOS / Linux with **Docker** and **Docker Compose** running (disk image on internal APFS if developing on an external SSD).
- **Python 3.12** (`requires-python = ">=3.12,<3.13"`, validated on Python `3.12.13`) and **Node.js 20+** (validated on Node.js `v24.12.0`).
- Optional: GitHub CLI (`gh`) or a fine-grained GitHub PAT for PR publication, and a Gemini API key for live embeddings/patch generation.

### 1. Start Qdrant
```bash
docker compose up -d
curl -s http://127.0.0.1:6333/healthz
```

### 2. Configure Environment
Copy `.env.example` into `repofixer/backend/.env` and `repofixer/frontend/.env.local` (never commit `.env` files):
```bash
cp .env.example repofixer/backend/.env
# Set matching REPOFIXER_API_TOKEN in repofixer/frontend/.env.local
```

### 3. Install Dependencies
```bash
# Backend (from an internal APFS virtual environment)
pip install fastapi uvicorn pydantic langgraph google-genai httpx pytest

# Frontend
cd repofixer/frontend && npm install
```

## Environment Configuration

See [`.env.example`](.env.example) for all variables and safe defaults. Key controls:
- `REPOFIXER_API_TOKEN`: Required bearer token protecting all `/api/v1/*` backend routes and used by the Next.js proxy.
- `ALLOW_EXTERNAL_CODE_EMBEDDING` (default `false`): Must be `true` to send screened code chunks to Gemini embeddings.
- `ALLOW_EXTERNAL_CODE_GENERATION` (default `false`): Must be `true` to call Gemini for issue analysis, planning, and patch generation.
- `ALLOW_DEPENDENCY_NETWORK_PROVISIONING` (default `false`): Must be `true` to enable M2 restricted PyPI wheel downloading when dependencies are missing from the local cache/wheelhouse.
- `GITHUB_TOKEN`: Required only for M5 GitHub PR publication (and private repo access).
- `REPOFIXER_BACKEND_URL` (frontend, default `http://127.0.0.1:8000`): Backend URL for Next.js API proxy routes.

## Running Locally

```bash
# Terminal 1: FastAPI backend
cd repofixer/backend
set -a && source .env && set +a
PYTHONPATH=. python3 -m uvicorn app.api.app:create_app --factory --host 127.0.0.1 --port 8000

# Terminal 2: Next.js frontend
cd repofixer/frontend
npm run dev -- --port 3000
```

Verify health:
```bash
curl -s http://127.0.0.1:8000/healthz
# {"status":"ok"}
```

Open `http://localhost:3000` in your browser.

## Testing

```bash
# Full backend test suite (offline unit + real Docker tests where Docker is available)
PYTHONPATH=repofixer/backend pytest -q repofixer/backend/tests

# Focused M2-M5 security & integration suites
PYTHONPATH=repofixer/backend pytest -v \
  repofixer/backend/tests/test_wheel_downloader.py \
  repofixer/backend/tests/test_wheel_verifier.py \
  repofixer/backend/tests/test_m4_hybrid_workflow_integration.py \
  repofixer/backend/tests/test_pytest_plugin_metadata.py \
  repofixer/backend/tests/test_m5_production_hardening.py

# Frontend checks (Vitest + Node integration tests + typecheck + lint + production build)
cd repofixer/frontend && npm test && npx tsc --noEmit && npm run lint && npm run build
```

## Screenshots

- **Repositories Dashboard:** ![Repositories](repofixer/docs/screenshots/repositories.png)
- **Agent Runs & Diff Preview:** ![Runs](repofixer/docs/screenshots/runs.png)
- **Patch Review & Diff Details:** ![Reviews Diff](repofixer/docs/screenshots/reviews-diff.png)
- **Isolated Test Execution (M4) & Human Approval (M5):** ![Reviews Approval](repofixer/docs/screenshots/reviews-approval.png)
- **Analytics Dashboard:** ![Analytics](repofixer/docs/screenshots/analytics.png)

## Example / Demo Workflow (`pytest-dev/pytest-repeat` Issue #59)

RepoFixer was validated end-to-end on [`pytest-dev/pytest-repeat`](https://github.com/pytest-dev/pytest-repeat) Issue #59 (*"Organize pytest arguments into a group"*):
- **Repository ID:** `e88484a9-fbdd-4c8e-81e8-b6f9d65cf965`
- **Run ID:** `1a57af67-f0cc-4c4c-ae14-925be1f5ecf6`
- **Base Commit:** `a84eaa91965a00af03d8c3576e5b0f32114a06c8`
- **Patch SHA-256:** `580f81c4f9760dc261ad26b3aa8d10b535164a322b34dc2badcd7aeb27939fe3`

1. **Connect & Index (`/repositories`):** `pytest-dev/pytest-repeat` indexed (`2 Python files · 19 chunks · 0 parse errors`) and detected as `Compatible` / `M4 Ready` (`pytest`).
2. **Generate Patch (`/runs`):** Grounded fix plan and unified diff generated for `pytest_repeat.py` and structurally validated (`Validation Passed`).
3. **Hybrid Provisioning & Offline Test Execution (`/reviews`):**
   - M2 downloaded `pytest==9.2.0` and transitive wheels (`iniconfig`, `packaging`, `pluggy`, `pygments`) over an `--internal` Docker network + PyPI-only proxy.
   - M3 verified SHA-256 hashes, metadata, and archive safety, persisted a signed `DependencyResolutionRecord`, and installed offline (`--network none`).
   - Static `pytest11` metadata exposed `--count` and `@pytest.mark.repeat`, and M4 executed `python3 -m pytest -q -o cache_dir=/tmp/pytest_cache` inside a `--network none` container: **`16 passed in 0.24s`**.
4. **Human Approval & PR Publication (M5):** Approval controls unlock only after M4 passes; historical publication checks on `V-2007-P/repofixer-pr-test` produced PR #2 and PR #3.

## Limitations

- **Language support:** Python repositories using `pytest` or `unittest` only.
- **Binary wheels only:** M2 wheel acquisition enforces `--only-binary=:all:` and does not build source distributions (`sdist`).
- **Build-backend isolation:** Repository `setup.py` and build backends are never executed; `pytest11` plugin discovery relies on static `pyproject.toml` / `setup.cfg` declarations.
- **Analytics dashboard (`/analytics`):** Renders an empty state (`No evaluation metrics yet`) until evaluation runs are recorded.
- **Development server model:** Currently targets local single-operator development (`127.0.0.1` + SQLite) rather than multi-tenant production deployment.
