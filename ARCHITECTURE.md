# RepoFixer architecture

## Scope

RepoFixer is a general-purpose, human-in-the-loop system that turns a GitHub repository URL and issue reference into a reviewed candidate patch. Its intended lifecycle is: ingest repository context, parse and index code, retrieve evidence, plan and generate a patch, run bounded validation in isolation, collect human approval, and only then create a pull request.

Milestone 5 adds durable human approval, an authenticated API boundary, least-privilege GitHub pull request integration, and recoverable branch/commit/push/PR orchestration to the Milestone 1–4 foundations. Hybrid dependency provisioning (`wheel_downloader.py`, `wheel_verifier.py`, `hybrid_provisioner.py`), static `pytest11` plugin metadata discovery (`pytest_plugin_metadata.py`), and the Milestone 6 FastAPI + Next.js workspace (`/repositories`, `/runs`, `/reviews`, `/analytics`) are implemented for local operator use.

## Architectural style

RepoFixer will be a modular monolith: one deployable backend with explicit internal module boundaries, a separate Next.js frontend, and locally operated supporting infrastructure. This keeps cross-cutting workflows coherent while preserving a future path to extract a module only when operational evidence justifies it.

## System boundaries

```text
Next.js frontend  <---- SSE/HTTP ---->  FastAPI API
                                         |
                                application modules
     ingestion | parsing | rag | agents | execution | approval
                                         |
      PostgreSQL | Qdrant | Docker | GitHub | Gemini | observability
```

The frontend renders workspaces and streams execution progress. It must not directly own credentials or call privileged infrastructure. FastAPI is the sole HTTP boundary. Application modules coordinate through typed models and service interfaces rather than HTTP calls to one another.

## Backend module boundaries

| Module | Responsibility | Must not own |
| --- | --- | --- |
| `core` | configuration, logging, errors, shared primitives | product workflows |
| `ingestion` | repository acquisition and file selection | parsing/indexing strategy |
| `parsing` | Tree-sitter and Python AST extraction | retrieval ranking |
| `rag` | embeddings, BM25, Qdrant, hybrid retrieval, reranking | patch execution |
| `agents` | LangGraph orchestration, plans, bounded reflection | direct transport concerns |
| `execution` | isolated Docker commands and test-result capture | GitHub PR creation |
| `integrations` | Gemini, GitHub, LangSmith, Qdrant adapters | domain orchestration |
| `models` | SQLAlchemy persistence models and repository abstractions | API serialization policy |
| `api` | FastAPI routes, request/response schemas, SSE | business decisions |

Cross-module calls should be narrow, typed, and directed through an owning module's public interface. Database entities and provider SDK objects must not leak across the API boundary.

## Implemented Milestone 1 foundation

The ingestion module accepts only credential-free public HTTPS `github.com/owner/repository` URLs, creates a unique workspace below a configurable path rooted under the approved internal APFS workspace base, records the canonical repository URL, selected branch (when applicable), resolved commit SHA, workspace path, and service-issued operation identifier, and can remove only registered workspaces. Configuration resolves symlinks and verifies an existing ancestor is on the approved device before workspace creation. Git access is isolated behind an injectable client and uses argument arrays, an allowlisted environment, disabled prompts, disabled hooks, disabled LFS smudging, and no global/system Git configuration.

Python file selection is deterministic: it considers `.py` files, preserves relative paths, applies root and nested `.gitignore` rules where supported (including simple negation), excludes known dependency/build directories, symlinked directories, AppleDouble metadata, and common generated-file patterns, applies a size limit, and reports exclusions or unreadable candidates. The parsing module independently parses each selected file with the standard-library `ast` module and returns typed module, import (including aliases), and symbol metadata. A file-level failure is represented in that file's result and does not halt later files. Decorated symbols retain their decorator span; async status and definitions under control-flow blocks are represented.

Current limitations: `.gitignore` support intentionally does not implement every Git wildmatch edge case or re-inclusion beneath an already-pruned ignored directory; Python is the only supported language; and symbols defined in expression-only scopes are not separately modeled.

## Implemented Milestone 2 retrieval

The `rag` module converts successful Python AST results into deterministic symbol-level chunks. Each chunk carries repository and commit identity, source path, module and symbol identity, optional parent, source line range, imports, docstring, and content. Chunk IDs hash the identity and normalized source content, so changed source or a changed commit produces a new point. Classes retain only class-level content while methods are independent chunks, avoiding duplicate method bodies. Oversized symbols split on original source-line boundaries; imports are metadata rather than injected repeatedly into chunk text.

Embedding is behind a provider protocol. The Google Gen AI adapter uses `gemini-embedding-001` with the deliberately configured 768-dimensional output: `RETRIEVAL_DOCUMENT` for indexed code and `CODE_RETRIEVAL_QUERY` for searches. External code embedding is disabled unless `ALLOW_EXTERNAL_CODE_EMBEDDING=true` is explicitly configured. Before a provider request, a best-effort local detector blocks common private-key material, API keys, tokens, and credential assignments; it cannot guarantee detecting every secret. The document-screening result records only a skipped chunk ID and reason, never the matched source. Only eligible chunk text/query text is sent to Gemini. Calls batch, retry a bounded number of times, validate finite numeric vectors, and use a bounded LRU cache keyed by model, dimensions, task type, and content. The SDK is imported lazily; no provider call is made in tests. API keys and provider exception details are never logged or returned by this boundary.

Qdrant is accessed through an HTTP adapter that creates a cosine collection, keyword payload indexes for repository ID and commit SHA, and deterministic UUID point IDs. Each point persists only the chunk metadata/content plus its vector. Search and deletion filters always include both repository ID and commit SHA, preventing results from other revisions leaking into a retrieval. Docker Compose binds Qdrant to localhost and defines a named Qdrant volume; the Docker Desktop disk-image location must still be verified separately to ensure internal-APFS storage.

The dependency-free lexical index implements BM25 for the current process, preserving exact identifiers while also tokenizing snake_case parts. An integrated retrieval service runs dense and lexical backends under identical repository/commit filters, merges results through deterministic reciprocal-rank fusion (k=60), then optionally applies an identifier/content/docstring-aware heuristic reranker and parent-class expansion within a character limit. A one-backend response is explicitly marked degraded; two failed backends are an error. Chunk source-range invariants and Qdrant response success structures are validated at their boundaries. The shipped benchmark fixture runs the real local components with deterministic vectors over lexical, semantic, ambiguous, and negative queries; its current results do not show a hybrid/reranking improvement and it is a small regression signal, not a production-quality claim. No full Git-wildmatch implementation, multi-language chunker, persistent lexical index, or production benchmark corpus is implemented in this milestone.

## Implemented Milestone 3 workflow

The `agents` module contains one LangGraph workflow: issue analysis → repository retrieval → context analysis → grounded fix planning → candidate patch generation → deterministic patch validation. Issue analysis can stop immediately as insufficient-information, unsupported-task, or no-fix-needed. Retrieval uses the existing `HybridRetrievalService` and turns its hits into typed evidence; no evidence stops as insufficient-evidence. Context findings and planned changes must match retrieved path, symbol, and line metadata.

The patch validator never applies a diff. It accepts only bounded, non-empty unified diffs against paths already present in the grounded plan, rejecting absolute/traversal/`.git`/sensitive paths (including `.env.*`), binary content, malformed sections or hunk counts, excessive size, and excessive file count. Invalid candidates pass only validator error summaries to reflection. The graph permits three generation attempts total, then returns `retry_exhausted`; provider/retrieval failures return structured failure outcomes. Gemini generation is an optional lazy adapter using `GEMINI_API_KEY`, but it is disabled until `ALLOW_EXTERNAL_CODE_GENERATION=true` is set and locally blocks likely secret material before any request; all tests inject fakes. The diff validator is structural: it cannot prove semantic correctness or restrict a grounded-file edit to an exact evidence line range. Docker execution, repository commands, test execution against a target repository, human approval, commits, and pull requests are not implemented.

## Implemented Milestone 4 execution

The `execution` module implements a bounded LangGraph pipeline (`PatchExecutionWorkflow`): execution workspace preparation → patch application → test-command selection → hardened Docker execution → result analysis → reflection/correction (up to three execution attempts total).

- **Workspace isolation:** `ExecutionWorkspaceManager` creates per-attempt `exec-*` directories under `/private/tmp/repofixer-execution` (internal APFS storage, independent of `TMPDIR` and never on the external SSD), verifies the source repository's `HEAD` matches `expected_commit_sha`, clones only the verified commit into the isolated directory, tracks operation ownership by UUID, and cleans up temporary workspaces in `finally` without masking execution errors.
- **Patch application:** `GitPatchApplier` revalidates diffs with `validate_patch`, verifies `HEAD`, blocks symlink escapes, and runs `git apply --check` followed by `git apply` with hooks disabled. The original repository is never modified.
- **Test command allowlist & dependency policy:** `PythonTestCommandSelector` inspects only safe Python metadata (`pyproject.toml`, `pytest.ini`, `tox.ini`, `setup.cfg`, `requirements.txt`) and selects only from `pytest` or `python -m unittest`. LLM-suggested commands, repository shell scripts, `Makefile`, `Dockerfile`, and `docker-compose.yml` are never executed. With network disabled, repositories declaring third-party dependencies without a configured trusted wheelhouse return `dependency_unavailable` (`blocked`).
- **Docker security & resource defaults:** `DockerTestRunner` defaults to the Docker Hub official multi-arch image pinned by verified SHA-256 digest (`python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`) and rejects any unpinned tag or image repository outside `TRUSTED_DOCKER_REPOSITORIES` (`python`, `docker.io/library/python`, `repofixer-python-test`). It enforces `--network none`, `--cap-drop ALL`, `--security-opt no-new-privileges:true`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, non-root `--user 65534:65534`, `--cpus 1.0`, `--memory 512m` (`--memory-swap 512m`), `--pids-limit 64`, `timeout_seconds=120`, and `max_output_bytes=65536` (tuned for an 8 GB M2 MacBook Air). Host credentials, home directories, external SSD paths, and the Docker socket are never mounted or passed. Containers are force-removed on success, failure, and timeout. If Docker is unavailable, execution fails with `docker_unavailable` and never falls back to host execution.
- **Retry behavior & failure categories:** Only `test_failure` and `timeout` trigger reflection and patch regeneration (up to 3 attempts total). Permanent failures (`patch_validation_failed`, `patch_application_failed`, `workspace_error`, `docker_unavailable`, `unsupported_repository`, `dependency_unavailable`, `infrastructure_failure`, `resource_limit_exceeded`) stop immediately.
- **Limitations & known risks:** Docker provides container-level isolation, not a formal security proof against kernel vulnerabilities; offline dependency execution requires either stdlib/preinstalled packages or a provisioned trusted wheelhouse; only Python repositories with standard `pytest`/`unittest` layouts are supported.

## Implemented Milestone 5 approval and GitHub publication

- **Persistence (`models/approval.py`):** `SqliteApprovalStore` persists `ApprovalRequest`, `ApprovalDecisionRecord`, and `PublicationState` in SQLite (WAL mode, `busy_timeout=5000`, `0700` directory permissions, `0600` permissions enforced on `.db`, `-wal`, and `-shm` files after initialization and writes, explicit `BEGIN IMMEDIATE` transactions, and a partial unique index on active requests) at `~/Library/Application Support/repofixer/repofixer.db` (configurable via `ApprovalSettings.db_path`, rejecting symlinks, `/private/tmp`, `/tmp`, and `/Volumes`). State survives process restarts and OS reboots, though SQLite is not backed up automatically; operators should back up the `.db` file (with `.db-wal`/`.db-shm` or via `sqlite3 .backup`) using standard filesystem backups.
- **Human approval & authenticated API boundary (`api/approval.py`):** `ApprovalApiBoundary` protects approval creation, retrieval, decision submission (`approved`, `rejected`, `changes_requested`), and history behind `TokenAuthenticator` (constant-time token verification). Approvals are bound to `patch_sha256`, `base_commit_sha`, `repository_id`, and `expires_at`; any patch or base-commit drift marks the request `stale`. No FastAPI server entry point is started yet; Milestone 6 wires these typed schemas and boundary methods to HTTP routes and the frontend.
- **GitHub integration & publication (`integrations/github.py`, `agents/publication_workflow.py`):** `GitHubHttpClient` uses `GITHUB_TOKEN` (least-privilege `Contents: write` and `Pull requests: write`) without ever logging tokens, putting tokens in remote URLs, or exposing tokens to Docker, and applies bounded `Retry-After` retries only to idempotent `GET` requests while failing fast on `POST` rate limits. `SubprocessPublicationGit` clones into `/private/tmp/repofixer-publication/pub-*`, creates a unique `repofixer/*` feature branch (never targeting `base_branch` and never force-pushing), verifies only `allowed_paths` are modified, pushes via ephemeral `GIT_ASKPASS`, verifies the remote SHA, and creates or reuses an open PR via idempotency checks. `PublicationWorkflow` records `approval_verified`, `branch_created`, `patch_applied`, `commit_created`, `branch_pushed`, `remote_verified`, and `pull_request_created` so interrupted runs resume without duplicate commits or PRs, and `SqliteApprovalStore.claim_publication` serializes concurrent publication attempts.

## Implemented Hybrid Dependency Provisioning & Plugin Discovery

- **Hybrid orchestrator (`execution/hybrid_provisioner.py`):** `HybridDependencyProvisioner` coordinates: (1) validated cache lookup via digest-signed `DependencyResolutionRecord` (`m4-resolution-record-v1`), (2) offline local wheelhouse provisioning (`allow_network_provisioning=False`), (3) M2 restricted binary wheel download when `ALLOW_DEPENDENCY_NETWORK_PROVISIONING=true`, (4) M3 independent verification and `--network none` offline installation, and (5) post-install `site-packages` integrity validation (rejecting symlinks and escaping paths).
- **M2 restricted downloader (`execution/wheel_downloader.py`):** `IsolatedWheelDownloader` + `DockerWheelDownloader` run `pip download --only-binary=:all:` against `https://pypi.org/simple` inside an ephemeral Docker `--internal` network routed exclusively through `AllowlistingEgressProxy` (HTTPS `CONNECT` to `pypi.org` and `files.pythonhosted.org` on port `443` only). Repository workspaces, host home directories, and credentials are never mounted.
- **M3 independent verification & offline install (`execution/wheel_verifier.py`):** `IndependentWheelVerifier` computes SHA-256 hashes, validates PEP 427 filenames against `.dist-info/METADATA` and `.dist-info/WHEEL`, checks Python/ABI/platform compatibility, rejects ZIP path traversal, absolute paths, symlinks, duplicate entries, and `.pth` files by default, enforces size/expansion/entry-count limits, and checks transitive `Requires-Dist` completeness. `DockerVerifiedOfflineInstaller` installs verified wheels using `--network none`, `--no-index`, `--find-links=/verified-wheels`, `--require-hashes`, `--no-deps`, `--read-only`, `--cap-drop ALL`, and `--user 65534:65534`.
- **Static `pytest11` plugin discovery (`execution/pytest_plugin_metadata.py`):** `extract_pytest_plugin_metadata` statically parses `[project.entry-points.pytest11]` / `[tool.poetry.plugins.pytest11]` (`pyproject.toml`) and `[options.entry_points]` (`setup.cfg`) using strict identifier validation without ever executing `setup.py` or build backends. `materialize_pytest_plugin_dist_info` writes read-only `.dist-info` metadata into a per-run directory mounted at `/opt/repofixer-repo-meta:ro` (separate from `/opt/repofixer-deps:ro`), enabling `pytest` to discover repository plugins inside `--network none` containers.

## Implemented Milestone 6 API & Frontend Workspace

- **FastAPI transport (`api/app.py`, `api/repositories.py`, `api/runs.py`, `api/reviews.py`):** Exposes `/healthz` and bearer-token-protected `/api/v1/*` endpoints backed by SQLite stores (`repositories`, `runs`, `executions`, `approvals`, `publications`) with startup reconciliation for interrupted runs and publications.
- **Next.js frontend (`repofixer/frontend`):** Server-side API proxy routes (`/api/*` -> `REPOFIXER_BACKEND_URL/api/v1/*`) attach `REPOFIXER_API_TOKEN` without exposing it to the browser, backing `/repositories`, `/runs`, `/reviews`, and `/analytics`.

## Technology responsibilities

| Technology | Intended responsibility |
| --- | --- |
| Python 3.12, FastAPI, Pydantic | typed backend API, validation, configuration |
| SQLAlchemy, PostgreSQL | durable jobs, repositories, patches, approvals, evaluation metadata |
| Tree-sitter, Python AST | language-aware code structure extraction |
| Gemini embeddings, Qdrant, BM25, reranker | hybrid code retrieval pipeline |
| LangChain, LangGraph, Gemini API | bounded issue-to-patch orchestration and model access |
| Docker, pytest, GitPython/Git CLI | isolated validation and repository worktrees |
| Next.js, TypeScript, Tailwind, shadcn/ui, Monaco | engineering workflow interface |
| Server-Sent Events | one-way live execution status to the UI |
| LangSmith, RAGAS, custom benchmarks | traces, retrieval quality, and system evaluation |

## Security and operational requirements

- Read secrets only from environment-backed configuration; never log them or send them to the browser.
- Treat repository code, issue text, tool output, and model output as untrusted input.
- Execute generated commands only in hardened Docker environments: run as a non-root user; enforce CPU, memory, process-count, wall-time, and disk limits; use only restricted, explicitly required mounts; never use privileged containers; disable networking by default; and never inject host credentials into execution containers.
- Use least-privilege, short-lived GitHub credentials; a PR requires recorded human approval.
- Redact credentials from logs, traces, errors, and artifacts. Retain execution artifacts with defined access controls and lifecycle rules.
- Apply time, retry, token, and correction-loop limits to prevent unbounded agent activity.

## UI principles

The eventual UI is a professional engineering SaaS product inspired by Linear, Vercel, and GitHub: spacious layouts, calm hierarchy, restrained color, subtle borders, and purposeful motion. Avoid chat-centric layouts, dense card grids, decorative gradients, and ambiguous status. The five planned workspaces are Overview, Repository, Agent Execution, Patch Review, and Analytics/Evaluation. Agent Execution must foreground timeline, evidence, tool activity, and tests.
