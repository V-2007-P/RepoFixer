function withCsrfHeaders(base: Record<string, string> = {}): Record<string, string> {
  const token = (globalThis as { __repofixerCsrfToken?: string | null }).__repofixerCsrfToken;
  return token ? { ...base, "X-CSRF-Token": token } : base;
}

export type RepositoryStatus = "pending" | "indexing" | "ready" | "failed" | "deleting";

export type IndexingJobStatus =
  | "queued"
  | "cloning"
  | "parsing"
  | "embedding"
  | "indexing"
  | "ready"
  | "failed"
  | "cancelled";

export interface IndexingStatusResponse {
  job_id: string;
  repository_id: string;
  status: IndexingJobStatus;
  resolved_commit_sha: string | null;
  files_selected: number;
  parse_errors_count: number;
  chunks_count: number;
  skipped_secrets_count: number;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export type OverallCompatibilityStatus = "ready" | "partially_supported" | "unsupported";
export type LanguageCapabilityStatus = "supported" | "detection_only" | "unsupported";
export type CoreCapabilityStatus = "supported" | "unsupported";
export type ExecutionCapabilityStatus = "supported" | "blocked" | "unsupported";

export interface LanguageDetection {
  name: string;
  file_count: number;
  byte_count: number;
  percentage: number;
}

export interface ExecutionRiskIndicator {
  code: string;
  severity: "info" | "warning" | "blocking";
  message: string;
  evidence_path: string | null;
}

export interface RepositoryProfile {
  languages: LanguageDetection[];
  language_distribution: Record<string, number>;
  frameworks: string[];
  dependency_manifests: string[];
  package_managers: string[];
  test_frameworks: string[];
  test_config_files: string[];
  layout_indicators: string[];
  risk_indicators: ExecutionRiskIndicator[];
  confidence: "high" | "medium" | "low";
  evidence: string[];
}

export interface CompatibilityReport {
  status: OverallCompatibilityStatus;
  language_detection: LanguageCapabilityStatus;
  code_analysis: CoreCapabilityStatus;
  patch_generation: CoreCapabilityStatus;
  test_execution: ExecutionCapabilityStatus;
  supported_capabilities: string[];
  unsupported_capabilities: string[];
  missing_requirements: string[];
  m4_ready: boolean;
  detected_execution_strategy: string | null;
  diagnostics: string[];
  blocking_reasons: string[];
  remediation_hints: string[];
}

export interface RepositoryCompatibilityResponse {
  repository_id: string;
  commit_sha: string | null;
  profile: RepositoryProfile;
  report: CompatibilityReport;
  analyzed_at: string;
}

export interface RepositorySummary {
  repository_id: string;
  full_name: string;
  canonical_url: string;
  default_branch: string | null;
  current_commit_sha: string | null;
  status: RepositoryStatus;
  latest_job: IndexingStatusResponse | null;
  compatibility?: RepositoryCompatibilityResponse | null;
  created_at: string;
  updated_at: string;
}

export class ApiClientError extends Error {
  code: string;
  status: number;

  constructor(code: string, message: string, status: number) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function parseResponse<T>(res: Response): Promise<T> {
  const data = (await res.json()) as Record<string, unknown>;
  if (!res.ok) {
    const detail = (data.detail as Record<string, unknown> | undefined) ?? data;
    const code = typeof detail.code === "string" ? detail.code : "request_failed";
    const message =
      typeof detail.message === "string" ? detail.message : `Request failed (${res.status})`;
    throw new ApiClientError(code, message, res.status);
  }
  return data as unknown as T;
}

export async function listRepositories(): Promise<RepositorySummary[]> {
  const res = await fetch("/api/repositories", { cache: "no-store" });
  const data = await parseResponse<{ items: RepositorySummary[] }>(res);
  return data.items;
}

export async function connectRepository(
  repositoryUrl: string,
  branch?: string,
): Promise<RepositorySummary> {
  const res = await fetch("/api/repositories", {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      repository_url: repositoryUrl,
      branch: branch?.trim() || null,
      auto_index: true,
    }),
  });
  return parseResponse<RepositorySummary>(res);
}

export async function getRepositoryStatus(repositoryId: string): Promise<IndexingStatusResponse> {
  const res = await fetch(`/api/repositories/${repositoryId}/status`, { cache: "no-store" });
  return parseResponse<IndexingStatusResponse>(res);
}

export async function reindexRepository(repositoryId: string): Promise<IndexingStatusResponse> {
  const res = await fetch(`/api/repositories/${repositoryId}/index`, {
    method: "POST",
    headers: withCsrfHeaders(),
  });
  return parseResponse<IndexingStatusResponse>(res);
}

export async function deleteRepository(repositoryId: string): Promise<void> {
  const res = await fetch(`/api/repositories/${repositoryId}`, {
    method: "DELETE",
    headers: withCsrfHeaders(),
  });
  await parseResponse<{ deleted: boolean }>(res);
}

export async function getRepositoryCompatibility(
  repositoryId: string,
  refresh = false,
): Promise<RepositoryCompatibilityResponse> {
  const suffix = refresh ? "?refresh=true" : "";
  const res = await fetch(`/api/repositories/${repositoryId}/compatibility${suffix}`, {
    cache: "no-store",
  });
  return parseResponse<RepositoryCompatibilityResponse>(res);
}
