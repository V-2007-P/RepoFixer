function withCsrfHeaders(base: Record<string, string> = {}): Record<string, string> {
  const token = (globalThis as { __repofixerCsrfToken?: string | null }).__repofixerCsrfToken;
  return token ? { ...base, "X-CSRF-Token": token } : base;
}

export type PatchRunStatus = "queued" | "running" | "completed" | "failed";

export type WorkflowStatus =
  | "running"
  | "success"
  | "insufficient_information"
  | "unsupported_task"
  | "no_fix_needed"
  | "insufficient_evidence"
  | "failed"
  | "retry_exhausted";

export interface IssueAnalysis {
  outcome: "actionable" | "insufficient_information" | "unsupported_task" | "no_fix_needed";
  summary: string;
  category: string;
  expected_behavior: string;
  observed_behavior: string;
  acceptance_criteria: string[];
  keywords: string[];
  ambiguities: string[];
}

export interface EvidenceSummary {
  path: string;
  symbol_name: string;
  line_start: number;
  line_end: number;
  score: number;
  rank: number;
}

export interface Finding {
  summary: string;
  evidence: [string, string, number, number][];
  confidence: number;
}

export interface InvestigationReport {
  affected_components: string[];
  findings: Finding[];
  unresolved_questions: string[];
}

export interface PlannedChange {
  path: string;
  symbol_name: string;
  reason: string;
  change_type: "modify" | "create_test";
}

export interface FixPlan {
  proposed_change: string;
  changes: PlannedChange[];
  regressions: string[];
  validation_considerations: string[];
}

export interface CandidatePatch {
  unified_diff: string;
  rationale: string;
}

export interface PatchValidation {
  valid: boolean;
  errors: string[];
  changed_paths: string[];
  diagnostics?: string[];
}

export interface PatchRunSummary {
  run_id: string;
  repository_id: string;
  commit_sha: string;
  issue_title: string;
  status: PatchRunStatus;
  workflow_status: WorkflowStatus | null;
  attempts: number;
  changed_paths: string[];
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface PatchRunDetailResponse {
  run_id: string;
  repository_id: string;
  commit_sha: string;
  issue_title: string;
  issue_url: string | null;
  status: PatchRunStatus;
  workflow_status: WorkflowStatus | null;
  attempts: number;
  error_code: string | null;
  error_message: string | null;
  failure_reason: string | null;
  issue_analysis: IssueAnalysis | null;
  evidence: EvidenceSummary[];
  investigation: InvestigationReport | null;
  plan: FixPlan | null;
  patch: CandidatePatch | null;
  validation: PatchValidation | null;
  review_only: boolean;
  created_at: string;
  updated_at: string;
}

export interface GenerationUsageSummary {
  requests_used_today: number;
  daily_cap: number;
  remaining_daily_budget: number;
  requests_used_minute: number;
  rpm_cap: number;
  tokens_used_minute: number;
  tpm_cap: number;
  last_reset_at: string;
}

export interface CreatePatchRunInput {
  title: string;
  description: string;
  labels?: string[];
  issueUrl?: string;
}

export class RunApiError extends Error {
  code: string;
  status: number;
  retryAfterSeconds?: number;

  constructor(code: string, message: string, status: number, retryAfterSeconds?: number) {
    super(message);
    this.code = code;
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

async function parseRunResponse<T>(res: Response): Promise<T> {
  const retryHeader = res.headers.get("retry-after");
  const retryAfterSeconds =
    retryHeader && /^\d+$/.test(retryHeader) ? Number(retryHeader) : undefined;

  const text = await res.text();
  let data: Record<string, unknown>;
  try {
    data = (text ? JSON.parse(text) : {}) as Record<string, unknown>;
  } catch {
    throw new RunApiError(
      "invalid_response",
      res.ok
        ? "Received an unexpected non-JSON response from the server."
        : `Request failed (${res.status}).`,
      res.status,
      retryAfterSeconds,
    );
  }

  if (!res.ok) {
    const detail = (data.detail as Record<string, unknown> | undefined) ?? data;
    const code = typeof detail.code === "string" ? detail.code : "request_failed";
    const message =
      typeof detail.message === "string" ? detail.message : `Request failed (${res.status})`;
    throw new RunApiError(code, message, res.status, retryAfterSeconds);
  }
  return data as unknown as T;
}

export async function createPatchRun(
  repositoryId: string,
  input: CreatePatchRunInput,
): Promise<PatchRunSummary> {
  const res = await fetch(`/api/repositories/${repositoryId}/runs`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      title: input.title.trim(),
      description: input.description.trim(),
      labels: (input.labels ?? []).map((l) => l.trim()).filter(Boolean),
      issue_url: input.issueUrl?.trim() || null,
    }),
  });
  return parseRunResponse<PatchRunSummary>(res);
}

export async function listPatchRuns(
  repositoryId?: string,
  limit = 50,
): Promise<PatchRunSummary[]> {
  const params = new URLSearchParams();
  if (repositoryId) {
    params.set("repository_id", repositoryId);
  }
  params.set("limit", String(limit));
  const res = await fetch(`/api/runs?${params.toString()}`, { cache: "no-store" });
  const data = await parseRunResponse<{ items: PatchRunSummary[] }>(res);
  return data.items;
}

export async function getPatchRun(
  runId: string,
  signal?: AbortSignal,
): Promise<PatchRunDetailResponse> {
  const res = await fetch(`/api/runs/${runId}`, { cache: "no-store", signal });
  return parseRunResponse<PatchRunDetailResponse>(res);
}

export async function getGenerationQuota(): Promise<GenerationUsageSummary> {
  const res = await fetch("/api/runs/quota", { cache: "no-store" });
  return parseRunResponse<GenerationUsageSummary>(res);
}
