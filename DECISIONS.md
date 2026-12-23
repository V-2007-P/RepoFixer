# Architecture decision record

## ADR-001: Use a modular monolith

**Status:** accepted — Milestone 0

RepoFixer will begin as a single backend application with explicit modules for ingestion, parsing, retrieval, orchestration, execution, integrations, persistence, and API transport. The issue-to-patch flow has strong transactional and observability needs; separate services would add coordination cost before there is evidence they are needed.

## ADR-002: Keep human approval before GitHub mutation

**Status:** accepted — Milestone 0

Generated patches may be inspected and validated automatically, but creating a GitHub pull request remains gated by explicit human approval. This reduces the risk of autonomous external mutations and establishes a clear audit point.

## ADR-003: Isolate generated-code execution

**Status:** accepted — Milestone 0

Repository tests and generated commands will eventually run inside constrained Docker environments, not directly in the API process. Exact sandbox policy, network controls, and platform support are deferred to Milestone 4.

## ADR-004: Use hybrid retrieval for code evidence

**Status:** accepted — Milestone 0

The planned retrieval system combines lexical BM25 and vector search with reranking. Code and issue language benefit from both exact identifier matching and semantic similarity. Implementation and measurement are deferred to Milestone 2.

## ADR-005: Make current capability explicit

**Status:** accepted — Milestone 0

Documentation must state whether an item is planned or implemented. In Milestone 0, only the repository foundation and documentation existed; subsequent milestones must update that status precisely as functionality is added.

## ADR-006: Restrict Milestone 1 acquisition to public HTTPS GitHub URLs

**Status:** accepted — Milestone 1

Milestone 1 accepts only credential-free `https://github.com/owner/repository` URLs. SSH, local paths, alternate schemes, URL credentials, query strings, and fragments are rejected before Git is invoked. Git operations are behind an injectable interface and each acquisition receives a generated workspace below a configured absolute temporary root. This narrows the attack surface and keeps tests independent of live GitHub access.

The configurable root is restricted to the approved internal workspace base after symlink resolution and device validation. Each workspace also has a service-issued operation identifier; cleanup rejects records that are forged, altered, or no longer owned.

## ADR-007: Use Python AST before language-general parsing

**Status:** accepted — Milestone 1

The initial parser uses the Python standard library's `ast` module to provide typed module, import, function, class, method, nested-symbol, docstring, location, and source extraction. Tree-sitter and other-language parsing remain planned; they are not represented as implemented capabilities.

The parser preserves import aliases, encoding declarations supported by Python's tokenizer, decorator spans, and async status. Its `.gitignore` support is deliberately partial and documented rather than presented as fully Git-compatible.

## ADR-008: Keep hybrid retrieval deterministic and adapter-bound

**Status:** accepted — Milestone 2

Milestone 2 indexes deterministic AST-derived symbol chunks and combines local BM25 with Qdrant dense retrieval using reciprocal-rank fusion with k=60. Qdrant and Gemini are accessed only through narrow adapters, so normal tests use deterministic fakes rather than live services. `gemini-embedding-001` is configured for 768 dimensions, and the Qdrant collection uses cosine similarity at the matching dimension. Retrieval is always scoped to a repository and immutable commit SHA.

The initial reranker is a deterministic identifier-overlap heuristic and parent-context expansion is limited to an already indexed class chunk. This deliberately avoids representing an LLM or cross-encoder reranker as implemented. The offline benchmark fixture is a regression guard, not evidence of general retrieval quality.

## ADR-009: Require explicit consent before external code embedding

**Status:** accepted — Milestone 2 correction

Repository source is untrusted and can contain credentials. Gemini embedding is therefore disabled by default and requires `ALLOW_EXTERNAL_CODE_EMBEDDING=true`. A best-effort secret detector rejects likely key material and credential assignments before any provider request; it records no secret values. The boundary uses document/query retrieval task types and an LRU cache with a fixed entry limit. This reduces accidental exposure but does not prove that arbitrary source is secret-free.

Hybrid retrieval may return a one-backend result only with an explicit degraded flag; a total backend failure is an error. This makes an outage observably different from a successful empty retrieval.

The offline benchmark is required to execute the implemented BM25, dense, hybrid, and reranking paths, but it does not establish that fusion improves quality. Its deterministic vectors make it suitable for regression testing only.

## ADR-010: Use one bounded LangGraph workflow for candidate patches

**Status:** accepted — Milestone 3

Milestone 3 uses a single typed LangGraph workflow rather than independent autonomous agents. It routes through issue analysis, retrieval, evidence-grounded investigation/planning, candidate generation, deterministic diff validation, and optional reflection. Generation is bounded to three attempts total. The graph never applies a patch or runs repository commands; those remain later milestones. LLM and retrieval dependencies are protocols so all workflow tests run with fakes.

The optional Gemini adapter is separately opt-in through `ALLOW_EXTERNAL_CODE_GENERATION=true`. Before sending an issue or retrieved source to Gemini, it uses the same best-effort secret detector as embeddings and blocks likely credential material. This protects against accidental default egress but is not a guarantee that arbitrary text contains no sensitive information.

## ADR-011: Isolate patch execution in hardened non-root Docker containers

**Status:** accepted — Milestone 4

Candidate patches are never applied to or tested in the original repository. Each execution attempt clones the verified commit into an owned `/private/tmp/repofixer-execution/exec-*` directory on internal APFS storage, applies the revalidated diff there, and runs only allowlisted Python test commands (`pytest` or `unittest`) inside a non-root, `--network none`, `--read-only`, capability-dropped Docker container using a trusted repository image pinned by `@sha256` digest (`python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` by default, verified against Docker Hub `registry-1.docker.io`) with conservative CPU/memory/PID/timeout/output limits. If Docker is unavailable, execution fails safely without host fallback. Permanent failures (`docker_unavailable`, `unsupported_repository`, `dependency_unavailable`, `patch_application_failed`, `workspace_error`) do not trigger retries; retryable failures (`test_failure`, `timeout`) are capped at three execution attempts total.

## ADR-012: Persist human approvals in SQLite and bind publication to patch hash and base commit

**Status:** accepted — Milestone 5

Approval requests and publication state are persisted in SQLite (`SqliteApprovalStore`) at `~/Library/Application Support/repofixer/repofixer.db` (internal APFS storage outside `/private/tmp`) with `BEGIN IMMEDIATE` transactions, `0600` permissions, and a partial unique index on active requests, surviving process restarts and OS reboots without adding Redis or microservices. SQLite is not automatically backed up. Every approval is bound to `repository_id`, `base_commit_sha`, `patch_sha256`, and `expires_at`; any drift invalidates the approval as `stale` or `expired`. `PublicationWorkflow` records each external step (`approval_verified` through `pull_request_created`) and checks remote branch/PR state before mutating GitHub, preventing duplicate commits, force-pushes, or duplicate PRs.

## Open decisions

- Supported programming languages and their rollout order.
- Hosting/deployment target and production identity model.
- Database migration tool and local development environment format.
- Retention periods and access model for source snapshots, patches, logs, and traces.
- Docker sandbox profile and whether any network access is permitted during test execution.
