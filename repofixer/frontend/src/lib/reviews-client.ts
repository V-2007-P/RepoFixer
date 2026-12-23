import { ensureCsrfToken, getCachedCsrfToken, withCsrfHeaders } from "./auth-client";
import {
  RunApiError,
  type PatchRunDetailResponse,
  type PatchRunStatus,
  type PatchRunSummary,
} from "./runs-client";

export type ExecutionRecordStatus = "running" | "succeeded" | "failed";
export type ApprovalDecision = "approved" | "rejected";
export type ApprovalStatus =
  | "pending"
  | "approved"
  | "rejected"
  | "changes_requested"
  | "expired"
  | "stale"
  | "completed";

export interface RunApprovalResponse {
  run_id: string;
  approval_id: string;
  repository_id: string;
  base_branch: string;
  base_commit_sha: string;
  patch_sha256: string;
  changed_files: string[];
  status: ApprovalStatus;
  decision: string | null;
  actor: string | null;
  comment: string | null;
  decided_at: string | null;
  expires_at: string;
  stale_reason: string | null;
}

export interface ApproveRunPayload {
  decision: ApprovalDecision;
  comment?: string;
  base_branch?: string;
  expected_patch_sha256: string;
  expected_base_commit_sha: string;
}

export interface ApprovalEligibility {
  eligible: boolean;
  reason: string | null;
}

export interface FormattedApprovalError {
  message: string;
  requiresRefresh: boolean;
}

export type PublicationStatus =
  | "not_started"
  | "in_progress"
  | "completed"
  | "published"
  | "failed"
  | "blocked"
  | "pending_approval"
  | "rejected"
  | "changes_requested"
  | "expired"
  | "stale";

export interface RunPublicationResponse {
  run_id: string;
  approval_id: string;
  status: PublicationStatus | string;
  branch_name: string | null;
  base_branch: string | null;
  commit_sha: string | null;
  pull_request_number: number | null;
  pull_request_url: string | null;
  failure_reason: string | null;
}

export interface PublishRunRequest {
  expected_approval_id: string;
  expected_patch_sha256: string;
  expected_base_commit_sha: string;
}

export interface PublicationEligibility {
  eligible: boolean;
  reason: string | null;
}

export interface FormattedPublicationError {
  message: string;
  requiresRefresh: boolean;
}

export interface ValidationStrategySummary {
  strategy: string;
  run_existing_tests: boolean;
  requires_targeted_test_generation: boolean;
  require_base_failure: boolean;
  missing_test_dependencies: string[];
  preferred_test_runner: string;
  rationale: string;
}

export interface DifferentialCheckSummary {
  base_status: string;
  base_exit_code: number | null;
  patched_status: string;
  patched_exit_code: number | null;
  reproduced_on_base: boolean;
  passed_on_patched: boolean;
  expected_failure_classification: string;
  generated_test_paths: string[];
  summary: string;
}

export interface RunExecutionResponse {
  run_id: string;
  repository_id: string;
  commit_sha: string;
  patch_sha256: string;
  status: ExecutionRecordStatus;
  patch_application_status: string | null;
  test_command_id: string | null;
  test_command: string[];
  test_exit_code: number | null;
  execution_status: string | null;
  duration_seconds: number | null;
  failure_category: string | null;
  error_code: string | null;
  error_message: string | null;
  cleanup_status: string | null;
  stdout_excerpt: string;
  stderr_excerpt: string;
  validation_strategy?: ValidationStrategySummary | null;
  differential_check?: DifferentialCheckSummary | null;
  tests_already_existed?: boolean | null;
  generated_tests_created?: boolean;
  generated_test_paths?: string[];
  selected_test_framework?: string | null;
  created_at: string;
  updated_at: string;
}

export interface RunReviewResponse {
  run_id: string;
  repository_id: string;
  commit_sha: string;
  run_status: PatchRunStatus;
  patch_sha256: string | null;
  execution: RunExecutionResponse | null;
  approval: RunApprovalResponse | null;
  publication: RunPublicationResponse | null;
}

const FINALIZED_APPROVAL_STATUSES = new Set<ApprovalStatus>([
  "approved",
  "rejected",
  "changes_requested",
  "completed",
]);

export function getApprovalEligibility(
  detail: PatchRunDetailResponse | null,
  review: RunReviewResponse | null,
): ApprovalEligibility {
  if (!detail || !review) {
    return { eligible: false, reason: "Select a completed patch run to review." };
  }
  if (detail.status !== "completed" || review.run_status !== "completed") {
    return { eligible: false, reason: "Only completed patch runs can be approved or rejected." };
  }
  if (!detail.validation?.valid) {
    return { eligible: false, reason: "Patch validation must succeed before human approval." };
  }
  if (!review.patch_sha256) {
    return { eligible: false, reason: "Candidate patch SHA-256 is unavailable." };
  }
  const exec = review.execution;
  if (!exec || exec.status !== "succeeded") {
    return {
      eligible: false,
      reason: "A passing M4 isolated test execution is required before approval or rejection.",
    };
  }
  if (exec.patch_sha256 !== review.patch_sha256) {
    return {
      eligible: false,
      reason: "Executed patch SHA-256 does not match the current candidate patch. Refresh and re-run tests.",
    };
  }
  if (exec.commit_sha !== review.commit_sha) {
    return {
      eligible: false,
      reason: "Executed base commit does not match the pinned run commit. Refresh and re-run tests.",
    };
  }
  if (review.approval && FINALIZED_APPROVAL_STATUSES.has(review.approval.status)) {
    return {
      eligible: false,
      reason: `A finalized decision (${review.approval.status}) is already recorded for this run.`,
    };
  }
  return { eligible: true, reason: null };
}

export function formatApprovalError(err: unknown): FormattedApprovalError {
  if (err instanceof RunApiError) {
    if (err.code === "patch_hash_mismatch" || err.code === "base_commit_mismatch") {
      return {
        message:
          "The candidate patch or base commit has changed since this review was loaded. Refresh the review before submitting a decision.",
        requiresRefresh: true,
      };
    }
    if (err.code === "duplicate_approval") {
      return {
        message: `${err.message} Refresh the review to inspect the recorded decision.`,
        requiresRefresh: true,
      };
    }
    if (err.code === "execution_required") {
      return {
        message: err.message,
        requiresRefresh: false,
      };
    }
    return {
      message: `${err.code}: ${err.message}`,
      requiresRefresh: err.status === 409,
    };
  }
  if (err instanceof Error) {
    return { message: err.message, requiresRefresh: false };
  }
  return { message: "Approval submission failed.", requiresRefresh: false };
}

export function isEligibleForReview(run: PatchRunSummary): boolean {
  return run.status === "completed" && run.workflow_status === "success";
}

async function parseJsonResponse<T>(res: Response): Promise<T> {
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

export async function getRunReview(
  runId: string,
  signal?: AbortSignal,
): Promise<RunReviewResponse> {
  const res = await fetch(`/api/runs/${runId}/review`, { cache: "no-store", signal });
  return parseJsonResponse<RunReviewResponse>(res);
}

export async function getRunExecution(
  runId: string,
  signal?: AbortSignal,
): Promise<RunExecutionResponse | null> {
  const res = await fetch(`/api/runs/${runId}/execution`, { cache: "no-store", signal });
  if (res.status === 404) {
    return null;
  }
  return parseJsonResponse<RunExecutionResponse>(res);
}

export async function executePatchRun(runId: string): Promise<RunExecutionResponse> {
  if (typeof window !== "undefined" && !getCachedCsrfToken()) {
    await ensureCsrfToken().catch(() => null);
  }
  const res = await fetch(`/api/runs/${runId}/execute`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
  });
  return parseJsonResponse<RunExecutionResponse>(res);
}

export async function submitRunApproval(
  runId: string,
  payload: ApproveRunPayload,
): Promise<RunApprovalResponse> {
  if (typeof window !== "undefined" && !getCachedCsrfToken()) {
    await ensureCsrfToken().catch(() => null);
  }
  const res = await fetch(`/api/runs/${runId}/approval`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJsonResponse<RunApprovalResponse>(res);
}

export function getPublicationEligibility(
  detail: PatchRunDetailResponse | null,
  review: RunReviewResponse | null,
  nowMs: number = Date.now(),
): PublicationEligibility {
  if (!detail || !review) {
    return { eligible: false, reason: "Select a completed patch run to publish." };
  }
  if (detail.status !== "completed" || review.run_status !== "completed") {
    return { eligible: false, reason: "Only completed patch runs can be published." };
  }
  if (!detail.validation?.valid) {
    return { eligible: false, reason: "Patch validation must succeed before publication." };
  }
  if (!review.patch_sha256) {
    return { eligible: false, reason: "Candidate patch SHA-256 is unavailable." };
  }
  const exec = review.execution;
  if (!exec || exec.status !== "succeeded") {
    return { eligible: false, reason: "A passing M4 isolated test execution is required before publication." };
  }
  if (exec.patch_sha256 !== review.patch_sha256 || exec.commit_sha !== review.commit_sha) {
    return {
      eligible: false,
      reason: "Executed patch or base commit does not match the current candidate. Refresh and re-run tests.",
    };
  }
  const pub = review.publication;
  if (pub && (pub.status === "completed" || pub.status === "published")) {
    return { eligible: false, reason: "A pull request has already been published for this run." };
  }
  if (pub && pub.status === "in_progress") {
    return { eligible: false, reason: "GitHub publication is currently in progress." };
  }
  const approval = review.approval;
  if (!approval) {
    return { eligible: false, reason: "Explicit human approval is required before GitHub publication." };
  }
  if (approval.status === "completed") {
    return { eligible: false, reason: "Publication has already completed for this approval." };
  }
  if (approval.status !== "approved") {
    return {
      eligible: false,
      reason: `Cannot publish while approval status is '${approval.status}'.`,
    };
  }
  if (approval.patch_sha256 !== review.patch_sha256 || approval.base_commit_sha !== review.commit_sha) {
    return {
      eligible: false,
      reason: "Approved patch SHA-256 or base commit no longer matches the current run. Re-approval is required.",
    };
  }
  const expiresAtMs = Date.parse(approval.expires_at);
  if (!Number.isNaN(expiresAtMs) && expiresAtMs <= nowMs) {
    return { eligible: false, reason: "Human approval has expired. Re-approval is required before publication." };
  }
  return { eligible: true, reason: null };
}

export function formatPublicationError(err: unknown): FormattedPublicationError {
  if (err instanceof RunApiError) {
    if (
      err.code === "patch_hash_mismatch" ||
      err.code === "base_commit_mismatch" ||
      err.code === "approval_id_mismatch" ||
      err.code === "publication_stale" ||
      err.code === "publication_expired"
    ) {
      return {
        message: `${err.message} Refresh the review to inspect the updated state.`,
        requiresRefresh: true,
      };
    }
    if (err.code === "publication_in_progress") {
      return {
        message: "GitHub publication is already in progress. Refresh the review to check its current status.",
        requiresRefresh: true,
      };
    }
    if (err.code === "publication_blocked") {
      return {
        message: `GitHub publication is blocked: ${err.message}`,
        requiresRefresh: false,
      };
    }
    if (err.code === "publication_failed") {
      return {
        message: `GitHub publication failed: ${err.message}`,
        requiresRefresh: true,
      };
    }
    return {
      message: `${err.code}: ${err.message}`,
      requiresRefresh: err.status === 409,
    };
  }
  if (err instanceof Error) {
    return { message: err.message, requiresRefresh: false };
  }
  return { message: "GitHub publication request failed.", requiresRefresh: false };
}

export async function publishPatchRun(
  runId: string,
  payload: PublishRunRequest,
): Promise<RunPublicationResponse> {
  if (typeof window !== "undefined" && !getCachedCsrfToken()) {
    await ensureCsrfToken().catch(() => null);
  }
  const res = await fetch(`/api/runs/${runId}/publish`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJsonResponse<RunPublicationResponse>(res);
}

export type ActionApprovalType =
  | "dependency_download"
  | "dependency_install"
  | "external_network"
  | "docker_image_pull"
  | "risky_command";

export type ActionApprovalStatus =
  | "pending"
  | "approved"
  | "rejected"
  | "revoked"
  | "expired"
  | "consumed";

export interface ActionDependencyItem {
  package_name: string;
  normalized_name: string;
  version_spec: string;
  source: string;
  hashes: string[];
  purpose: string;
  resolved_version?: string;
  wheel_filename?: string;
  wheel_sha256?: string;
  compatibility_tags?: string;
  relationship?: "direct" | "transitive" | "";
  parent_or_reason?: string;
  provenance_status?: "available" | "unavailable" | "unknown" | "";
}

export interface ActionApprovalRequest {
  action_approval_id: string;
  repository_id: string;
  execution_context_id: string;
  commit_sha: string;
  action_type: ActionApprovalType;
  requested_action: string;
  purpose: string;
  dependencies: ActionDependencyItem[];
  network_targets: string[];
  docker_image: string | null;
  command: string[];
  binding_digest: string;
  status: ActionApprovalStatus;
  actor: string | null;
  comment: string | null;
  created_at: string;
  expires_at: string;
  decided_at: string | null;
  revoked_at: string | null;
  consumed_at: string | null;
}

export interface ActionApprovalListResponse {
  items: ActionApprovalRequest[];
}

export interface ActionApprovalDetailResponse {
  request: ActionApprovalRequest;
}

export async function listActionApprovals(
  options: {
    repositoryId?: string;
    status?: ActionApprovalStatus;
    executionContextId?: string;
  } = {},
  signal?: AbortSignal,
): Promise<ActionApprovalRequest[]> {
  const params = new URLSearchParams();
  if (options.repositoryId) params.set("repository_id", options.repositoryId);
  if (options.status) params.set("status", options.status);
  if (options.executionContextId) params.set("execution_context_id", options.executionContextId);
  const query = params.toString();
  const res = await fetch(`/api/action-approvals${query ? `?${query}` : ""}`, {
    cache: "no-store",
    signal,
  });
  const data = await parseJsonResponse<ActionApprovalListResponse>(res);
  return data.items ?? [];
}

export async function decideActionApproval(
  actionApprovalId: string,
  payload: { decision: "approved" | "rejected" | "revoked"; reason?: string },
): Promise<ActionApprovalDetailResponse> {
  if (typeof window !== "undefined" && !getCachedCsrfToken()) {
    await ensureCsrfToken().catch(() => null);
  }
  const res = await fetch(`/api/action-approvals/${actionApprovalId}/decision`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      decision: payload.decision,
      reason: payload.reason ?? "",
    }),
  });
  return parseJsonResponse<ActionApprovalDetailResponse>(res);
}
