# RepoFixer Release Checklist

## Completed Validations

- [x] **Backend full regression suite (Python 3.12.13):** `264 passed, 1 skipped` (`repofixer/backend/tests/test_structured_edits.py:356` skipped because pinned `python-atomicwrites` checkout is not present on host).
- [x] **Frontend automated tests, typecheck, lint & production build:** `npm test` (`7` Vitest + `20` Node tests passed), `tsc --noEmit`, `npm run lint`, and `npm run build` exited `0` (11 routes built).
- [x] **Visual documentation:** Genuine UI screenshots captured in `repofixer/docs/screenshots/` and referenced in `README.md`.
- [x] **M2 restricted downloader & egress proxy:** Real Docker `--internal` network test verified PyPI-only (`pypi.org`, `files.pythonhosted.org:443`) binary wheel download and direct bypass blocking.
- [x] **M3 independent verification & offline installer:** Unit + real Docker tests verified SHA-256 pinning, PEP 427 checks, ZIP traversal/symlink/`.pth` rejection, size limits, and `--network none` installation.
- [x] **M4 hybrid provisioning & plugin discovery:** Verified cache hit, offline wheelhouse, network-enabled cache miss, network-disabled block, corrupted record rebuild, static `pytest11` `.dist-info` registration, and `--network none` test execution (`pytest-dev/pytest-repeat` Issue #59: `16 passed in 0.24s`).
- [x] **M5 approval & GitHub publication hardening:** Verified PR timeout recovery, concurrent `claim_publication` single-winner locking, stale approval invalidation on patch/base-commit drift, `429`/`403` rate-limit handling, and controlled real PR creation on `V-2007-P/repofixer-pr-test` (PR #2 & PR #3).
- [x] **Live UI route audit:** Verified `/repositories`, `/runs`, `/reviews`, and `/analytics` at `http://localhost:3000` with zero console errors and zero failed API requests.
- [x] **Security & secret scan:** Verified `.gitignore`, fail-closed defaults, bearer auth on `/api/v1/*`, and zero hardcoded secrets in `repofixer/backend/app` and `repofixer/frontend/src`.

## Known Limitations

- Supports Python repositories with `pytest` or `unittest` only.
- M2 downloader enforces `--only-binary=:all:` (no source distribution builds).
- `pytest11` plugin discovery uses static `pyproject.toml` / `setup.cfg` parsing; repositories relying on dynamic `setup.py` entry-point generation are not supported.
- `/analytics` renders an empty state until evaluation runs are recorded.
- Rate-limit `429`/`403` retry behavior was validated with mocked HTTP responses.

## Release Requirements

- [ ] Confirm `.env` and `.env.local` are untracked and excluded before tagging.
- [ ] Confirm `ALLOW_EXTERNAL_CODE_EMBEDDING`, `ALLOW_EXTERNAL_CODE_GENERATION`, and `ALLOW_DEPENDENCY_NETWORK_PROVISIONING` default to `false` in `.env.example`.
- [ ] Review and archive or close temporary test PRs (`V-2007-P/repofixer-pr-test` PR #3) after sign-off if desired.
