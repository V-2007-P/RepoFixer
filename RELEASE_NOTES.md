# RepoFixer v0.1.0-rc.1 Release Notes

**Recommended Release Version:** `v0.1.0-rc.1` (pre-release candidate aligned with `pyproject.toml` and `repofixer/frontend/package.json` `0.1.0`)

## Highlights

- **M1 Repository Ingestion & Python AST Parsing:** Safe public HTTPS GitHub cloning into internal APFS workspaces, `.gitignore`-aware file selection, and AST symbol extraction.
- **M2 Hybrid Retrieval (Qdrant + BM25):** Commit-scoped Qdrant vector search (with optional Gemini embeddings behind explicit opt-in and local secret screening) fused with dependency-free BM25 lexical ranking.
- **M3 Grounded Agentic Patch Generation:** LangGraph workflow (`issue analysis -> retrieval -> context analysis -> fix planning -> patch generation -> structural diff validation`) with bounded reflection.
- **M4 Hybrid Dependency Provisioning & Hardened Docker Execution:**
  - Cache-first + optional local wheelhouse provisioning.
  - Restricted M2 binary wheel downloader (`--internal` Docker network + PyPI-only egress allowlisting proxy).
  - Independent M3 wheel verification (SHA-256 pinning, PEP 427 metadata, ABI/platform tags, ZIP traversal/symlink/`.pth` rejection, transitive completeness) and `--network none` offline installation.
  - Static `pytest11` plugin metadata discovery (`pyproject.toml` / `setup.cfg`) mounted read-only at `/opt/repofixer-repo-meta:ro` without executing `setup.py` or build backends.
  - Offline `--network none`, `--read-only`, `--cap-drop ALL`, non-root (`65534:65534`) test execution.
- **M5 Human Approval & Idempotent GitHub Publication:** Hash-bound and commit-bound approval (`ApprovalService`), ephemeral `GIT_ASKPASS` push without `--force`, timeout/concurrency recovery (`claim_publication`, `find_open_pull_request`), and bounded `GET` rate-limit handling.
- **M6 Next.js Workspace & Automated Tests:** `/repositories`, `/runs`, `/reviews`, and `/analytics` backed by server-side FastAPI proxy routes, plus Vitest + React Testing Library and Node integration test coverage.

## Verified Environment & Dependency Versions (Python 3.12.13)

- **Python:** `3.12.13` (`pip 26.3`)
- **Backend packages:** `fastapi 0.165.2`, `pydantic 2.14.4`, `langgraph 1.2.25`, `google-genai 3.8.0`, `httpx 0.29.0`, `uvicorn 0.56.0`, `pytest 9.2.0`
- **Frontend:** Next.js `15.5.29` (`next ^15.2.0`), React `19.0.0`, TypeScript `5.7.3`, Vitest `5.1.2`, Node.js `v24.12.0`
- **Infrastructure:** Docker `29.8.0`, Docker Compose `v5.5.1`, Qdrant `v1.16.2`

## Demo Workflow (`pytest-dev/pytest-repeat` Issue #59)

- **Repository ID:** `e88484a9-fbdd-4c8e-81e8-b6f9d65cf965`
- **Run ID:** `1a57af67-f0cc-4c4c-ae14-925be1f5ecf6`
- **Base Commit:** `a84eaa91965a00af03d8c3576e5b0f32114a06c8`
- **Patch SHA-256:** `580f81c4f9760dc261ad26b3aa8d10b535164a322b34dc2badcd7aeb27939fe3`
- **Result:** Hybrid provisioning verified `pytest==9.2.0` + transitive wheels, static `pytest11` metadata exposed `--count` and `@pytest.mark.repeat`, and M4 offline Docker execution passed **`16 passed in 0.24s`**.

## Known Limitations

- Supports Python repositories with `pytest` or `unittest` only.
- M2 downloader enforces `--only-binary=:all:` (no source distribution builds).
- `pytest11` plugin discovery uses static `pyproject.toml` / `setup.cfg` parsing (no dynamic `setup.py` execution).
- `/analytics` displays an empty state until evaluation runs are recorded.
- Rate-limit `429`/`403` retry logic is verified via mocked HTTP responses.

## Suggested GitHub Release Description

```markdown
## RepoFixer v0.1.0-rc.1

First release candidate of **RepoFixer**, a security-hardened, human-in-the-loop GitHub issue-to-patch system for Python repositories.

### Key Capabilities
- **Grounded AST + Hybrid RAG (Qdrant + BM25)** for repository indexing and evidence retrieval.
- **Hybrid Dependency Provisioning (M2 -> M3 -> M4):** PyPI-only `--internal` wheel downloader, independent SHA-256/PEP 427/archive verification, `--network none` offline installation, and static `pytest11` plugin discovery.
- **Hardened M4 Execution:** Offline Docker test sandbox (`--network none`, `--read-only`, `--cap-drop ALL`, `65534:65534`).
- **Hash-Bound M5 Approval & PR Publication:** Explicit human approval required before branch push (ephemeral `GIT_ASKPASS`, no force-push) and idempotent PR creation.
- **Next.js Workspace (M6):** `/repositories`, `/runs`, `/reviews`, and `/analytics` with server-side token proxying.

### Verification Summary
- Backend (Python 3.12.13): `264 passed, 1 skipped`
- Frontend: `7` Vitest + `20` Node tests passed, `tsc --noEmit`, `eslint`, and `next build` passed.
```
