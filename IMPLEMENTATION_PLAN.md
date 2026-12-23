# RepoFixer implementation plan

## Milestone 0 — foundation and documentation (complete)

Create the repository structure, architectural documentation, contribution guidance, ignore rules, and durable decisions. No application runtime, dependencies, provider connections, or frontend implementation is in scope.

**Acceptance criteria:** required documentation and directory structure exist; documentation consistently identifies Milestone 0 as the current scope; no application code, dependencies, credentials, or provider connections are added; and structure and secret scans pass.

## Milestone 1 — repository ingestion and Python AST parsing (complete)

Implement repository acquisition, safe checkout/worktree handling, Python source-file selection, and Python AST extraction with tests. Tree-sitter remains planned for a later language-expansion milestone.

**Acceptance criteria:** a public GitHub repository reference can be validated and acquired into an isolated internal workspace; configured file-selection rules produce a deterministic Python file set; Python source files yield structured AST extraction results with source locations, decorator spans, async state, and import aliases; malformed, unsupported, or unreadable files are reported without aborting the complete ingestion job; and automated tests cover successful acquisition, invalid URL, Git failure, controlled Git environment, revision selection, workspace cleanup, file selection, and parser failures.

## Milestone 2 — code indexing and hybrid RAG (complete)

Implement chunking, embeddings, Qdrant persistence, BM25, hybrid retrieval, reranking, and retrieval-quality tests/evaluation fixtures.

**Acceptance criteria:** (1) every indexable Python symbol yields a deterministic, content-sensitive chunk ID and records repository, commit, path, module, symbol, parent, original line range, imports, and docstring metadata; (2) external embedding is opt-in, blocks likely secrets before transmission, uses retrieval document/query tasks, bounded batches/retries/LRU cache, and validates returned numeric vectors; (3) the Qdrant adapter creates a cosine collection and payload indexes, scopes search/delete filters to repository and commit, and turns malformed or unsuccessful provider responses into controlled errors; (4) an integrated service invokes dense and lexical retrieval under identical filters, uses deterministic RRF (k=60), reranking, and bounded context expansion, explicitly reporting degraded or total backend failures; (5) a versioned offline fixture executes actual local BM25, fixed-vector dense, hybrid, and reranked paths with the same labels and queries, deduplicates rankings before metric calculation, and measures Recall@5, Precision@5, MRR, nDCG@5, and retrieval latency; and (6) unit tests cover normal, privacy, provider, store, and degraded-retrieval failure paths without live Gemini or Qdrant access.

## Milestone 3 — issue-to-patch orchestration (complete)

Implement the LangGraph workflow for issue analysis, evidence gathering, planning, patch generation, structured state, and bounded failure paths.

**Acceptance criteria:** a structured issue and repository/commit reference advance through the documented LangGraph nodes; issue outcomes, evidence, findings, plans, candidate patches, and validation results conform to typed schemas; findings and planned paths/symbols are grounded in retrieved evidence from that exact repository revision; external Gemini generation is opt-in and blocks likely secret material before a request; only structurally safe candidate diffs are accepted; terminal success, insufficient-evidence, provider failure, and retry-exhausted states are observable; generation cannot exceed three attempts; and graph transitions are covered by offline tests with model and retrieval dependencies faked.

## Milestone 4 — execution and reflection (complete)

Implement isolated Docker validation, pytest result capture, resource limits, and a bounded self-correction loop.

**Acceptance criteria:** validation commands run in the documented isolated container profile; pytest outcomes and relevant output are captured as structured results; configured execution limits are enforced; the correction loop stops at its configured maximum; and tests demonstrate rejection of disallowed execution settings plus success and failure result capture.

## Milestone 5 — approval and pull requests (current)

Implement patch review state, explicit human approval, least-privilege GitHub integration, and PR creation after approval only.

**Acceptance criteria:** candidate patches have durable review states; no PR creation path is available before explicit recorded approval; approved patches use the defined least-privilege integration boundary; successful and failed PR requests are recorded without exposing credentials; and automated tests cover approval gating and integration error handling.

## Milestone 6 — frontend

Implement the five planned workspaces with the stated design principles, typed API clients, and SSE-driven execution visibility.

**Acceptance criteria:** Overview, Repository, Agent Execution, Patch Review, and Analytics/Evaluation workspaces render their defined states; API client boundaries are typed; Agent Execution presents workflow timeline, contextual evidence, tool activity, and test results from SSE updates; and responsive/accessibility checks cover primary user paths.

## Milestone 7 — evaluation, security, and deployment

Add benchmark suites, RAGAS and custom evaluations, observability, security hardening, deployment configuration, and operational documentation.

**Acceptance criteria:** benchmark and evaluation suites run against versioned fixtures; traces and metrics support diagnosis without leaking secrets; security checks verify key isolation and approval controls; deployment configuration is documented and reproducible; and operational runbooks cover setup, monitoring, incident response, and rollback.

## Testing strategy

Each milestone adds focused unit tests near its module and integration tests for its boundaries. Provider APIs, Docker, GitHub, databases, and vector stores should be faked or containerized in automated tests as appropriate. The execution subsystem requires explicit security tests for isolation, limits, and command handling. End-to-end tests are introduced only after the relevant path exists and must not use production credentials.

## Completion rules

Before advancing a milestone, verify its documented acceptance criteria, run its relevant automated checks, update decisions and architecture where needed, and accurately distinguish implemented capability from planned capability.
