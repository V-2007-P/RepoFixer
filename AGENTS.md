# RepoFixer contributor guidance

## Current scope

This repository is at Milestone 5: human approval and least-privilege GitHub pull request integration. Do not add frontend screens or production deployment configuration until their assigned milestone is explicitly approved.

## Working conventions

- Preserve existing work and inspect the workspace before editing it.
- Keep RepoFixer a modular monolith. Add modules by responsibility, not by premature service boundaries.
- Python code belongs in `repofixer/backend/app`; tests belong in `repofixer/backend/tests`.
- Use Python 3.12, full type annotations, Pydantic at input/configuration boundaries, and environment-based configuration when implementation begins.
- Keep external-system access behind a narrow adapter boundary; API transport concerns belong in `api`; domain persistence models belong in `models`.
- Add focused tests with each implementation change. Never describe planned behavior as implemented behavior.
- Do not introduce a dependency unless the active milestone needs it and its purpose is documented.
- Never put credentials, access tokens, private repository URLs, or local environment files in version control.
- External embedding and external Gemini generation are disabled by default. Do not bypass their explicit consent or best-effort secret-screening boundaries; never log blocked source text or credential values.
- Agent-generated patches are untrusted candidate text only. Validate them structurally and apply/execute them only inside isolated internal-storage workspaces and hardened Docker containers; never apply, commit, or push them to original repositories.

## Documentation discipline

Update `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, and `DECISIONS.md` when a change affects boundaries, sequencing, or a lasting engineering decision. Keep `README.md` accurate about the repository's current state.

## External SSD development constraints

This workspace is on an external exFAT SSD. Keep Python virtual environments and Docker-managed storage on internal APFS storage. Do not rely on Unix ownership, executable-permission semantics, or symlink behavior being preserved on the SSD. Avoid starting or leaving long-running Git or Docker operations active while the SSD may be disconnected, and safely stop active operations before ejecting it.

## Validation

For documentation or structure changes, verify required files and directories and scan for accidentally tracked secrets. For code changes, run the smallest relevant test suite and report exactly what was run.
