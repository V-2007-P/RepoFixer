# Contributing to RepoFixer

Thank you for your interest in contributing to RepoFixer.

## Development Setup

1. **System Requirements:**
   - Python 3.12+ (validated on 3.13.3)
   - Node.js 20+ (validated on v24.12.0)
   - Docker & Docker Compose (for Qdrant and isolated M2/M3/M4 containers)
2. **External SSD Note (macOS):** Keep Python virtual environments, Docker disk images, SQLite databases (`~/Library/Application Support/repofixer`), and execution/cache roots (`/private/tmp/repofixer-*`) on internal APFS storage.
3. **Environment Configuration:**
   - Copy `.env.example` to `repofixer/backend/.env` and configure `repofixer/frontend/.env.local`.
   - Keep `ALLOW_EXTERNAL_CODE_EMBEDDING`, `ALLOW_EXTERNAL_CODE_GENERATION`, and `ALLOW_DEPENDENCY_NETWORK_PROVISIONING` set to `false` unless explicitly testing those integrations.
   - Never commit `.env`, `.env.local`, tokens, or local database files.

## Coding Conventions

- Keep RepoFixer a **modular monolith**; add modules by responsibility under `repofixer/backend/app/`.
- Use full Python type annotations, Pydantic models at input/configuration boundaries, and narrow protocol boundaries for external systems (`git`, GitHub, Docker, Gemini, Qdrant).
- Never execute untrusted repository code (`setup.py`, build backends, shell scripts) or AI-generated patches on the host.
- Update `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `DECISIONS.md`, and `README.md` when changing system boundaries or workflows.

## Testing Requirements

Before opening a pull request:
1. Run the full backend suite:
   ```bash
   PYTHONPATH=repofixer/backend pytest -q repofixer/backend/tests
   ```
2. Run focused tests for any modified execution, provisioning, or approval modules.
3. Run frontend checks if `repofixer/frontend` is modified:
   ```bash
   cd repofixer/frontend && npx tsc --noEmit && npm run lint && npm run build
   ```
4. Scan for accidentally tracked `.env` files or credentials (`git status`).

## Branch & PR Workflow

- Create a focused feature branch from `main` (never commit directly to `main`).
- Keep PRs scoped to one milestone or fix, with tests covering both success and failure/security paths.
