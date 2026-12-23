import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ReviewsPage from "@/app/reviews/page";
import { setCachedCsrfToken } from "@/lib/auth-client";
import { getApprovalEligibility, getPublicationEligibility, publishPatchRun } from "@/lib/reviews-client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const RUN_ID = "1a57af67-f0cc-4c4c-ae14-925be1f5ecf6";
const REPO_ID = "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965";
const COMMIT = "a84eaa91965a00af03d8c3576e5b0f32114a06c8";
const PATCH_SHA = "580f81c4f9760dc261ad26b3aa8d10b535164a322b34dc2badcd7aeb27939fe3";

function mockReviewEndpoints({
  executionStatus = "succeeded",
  execState = "passed",
  approvalStatus = null as string | null,
  publication = null as Record<string, unknown> | null,
}: {
  executionStatus?: "running" | "succeeded" | "failed";
  execState?: string;
  approvalStatus?: string | null;
  publication?: Record<string, unknown> | null;
}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url === "/api/repositories") {
      return jsonResponse({
        items: [
          {
            repository_id: REPO_ID,
            full_name: "pytest-dev/pytest-repeat",
            canonical_url: "https://github.com/pytest-dev/pytest-repeat.git",
            default_branch: "main",
            current_commit_sha: COMMIT,
            status: "ready",
            latest_job: null,
            compatibility: null,
            created_at: "2026-12-08T14:46:03Z",
            updated_at: "2026-12-08T14:46:11Z",
          },
        ],
      });
    }
    if (url.startsWith("/api/runs?")) {
      return jsonResponse({
        items: [
          {
            run_id: RUN_ID,
            repository_id: REPO_ID,
            commit_sha: COMMIT,
            issue_title: "Organize pytest arguments into a group",
            status: "completed",
            workflow_status: "success",
            attempts: 1,
            changed_paths: ["pytest_repeat.py"],
            error_code: null,
            failure_reason: null,
            created_at: "2026-12-08T14:47:00Z",
            updated_at: "2026-12-08T14:48:00Z",
          },
        ],
      });
    }
    if (url === `/api/runs/${RUN_ID}`) {
      return jsonResponse({
        run_id: RUN_ID,
        repository_id: REPO_ID,
        commit_sha: COMMIT,
        issue_title: "Organize pytest arguments into a group",
        status: "completed",
        workflow_status: "success",
        attempts: 1,
        error_code: null,
        failure_reason: null,
        issue_analysis: null,
        evidence: [],
        investigation: null,
        plan: null,
        patch: {
          unified_diff: "--- a/pytest_repeat.py\n+++ b/pytest_repeat.py\n@@ -1 +1 @@\n-old\n+new\n",
          rationale: "Group pytest arguments",
        },
        validation: {
          valid: true,
          errors: [],
          changed_paths: ["pytest_repeat.py"],
        },
        created_at: "2026-12-08T14:47:00Z",
        updated_at: "2026-12-08T14:48:00Z",
      });
    }
    if (url === `/api/runs/${RUN_ID}/review`) {
      return jsonResponse({
        run_id: RUN_ID,
        repository_id: REPO_ID,
        commit_sha: COMMIT,
        run_status: "completed",
        patch_sha256: PATCH_SHA,
        execution: {
          run_id: RUN_ID,
          repository_id: REPO_ID,
          commit_sha: COMMIT,
          patch_sha256: PATCH_SHA,
          status: executionStatus,
          patch_application_status: "applied",
          test_command_id: "pytest",
          test_command: ["python3", "-m", "pytest", "-q"],
          test_exit_code: executionStatus === "succeeded" ? 0 : 1,
          execution_status: execState,
          duration_seconds: 0.96,
          failure_category: executionStatus === "succeeded" ? "none" : "test_failure",
          error_code: executionStatus === "succeeded" ? null : "test_failure",
          error_message: executionStatus === "succeeded" ? null : "test execution failed",
          cleanup_status: "cleaned",
          stdout_excerpt: executionStatus === "succeeded" ? "16 passed in 0.24s" : "14 failed",
          stderr_excerpt: "",
          created_at: "2026-12-08T18:47:30Z",
          updated_at: "2026-12-08T18:47:34Z",
        },
        approval: approvalStatus
          ? {
              run_id: RUN_ID,
              approval_id: "approval-1",
              repository_id: REPO_ID,
              base_branch: "main",
              base_commit_sha: COMMIT,
              patch_sha256: PATCH_SHA,
              changed_files: ["pytest_repeat.py"],
              status: approvalStatus,
              decision: approvalStatus === "approved" || approvalStatus === "rejected" ? approvalStatus : null,
              actor: "operator",
              comment: "",
              decided_at: "2026-12-08T19:00:00Z",
              expires_at: "2026-12-09T19:00:00Z",
              stale_reason: null,
            }
          : null,
        publication,
      });
    }
    if (url === `/api/runs/${RUN_ID}/approval` && init?.method === "POST") {
      return jsonResponse({
        run_id: RUN_ID,
        approval_id: "approval-1",
        repository_id: REPO_ID,
        base_branch: "main",
        base_commit_sha: COMMIT,
        patch_sha256: PATCH_SHA,
        changed_files: ["pytest_repeat.py"],
        status: "rejected",
        decision: "rejected",
        actor: "operator",
        comment: "",
        decided_at: "2026-12-08T19:00:00Z",
        expires_at: "2026-12-09T19:00:00Z",
        stale_reason: null,
      });
    }
    return jsonResponse({}, 404);
  });
}

describe("ReviewsPage & eligibility helpers", () => {
  it("renders passing M4 execution, enables approval controls, and disables Create Pull Request until approved", async () => {
    const fetchMock = mockReviewEndpoints({ executionStatus: "succeeded", execState: "passed" });

    render(<ReviewsPage />);
    await waitFor(() => {
      expect(screen.getByText(/16 passed in 0\.24s/)).toBeInTheDocument();
    });

    const approveBtn = screen.getByRole("button", { name: /^Approve$/i });
    const rejectBtn = screen.getByRole("button", { name: /^Reject$/i });
    const publishBtn = screen.getByRole("button", { name: /Create Pull Request/i });

    expect(approveBtn).toBeEnabled();
    expect(rejectBtn).toBeEnabled();
    expect(publishBtn).toBeDisabled();

    // Clicking Reject opens confirmation (or submits) and never calls /publish.
    fireEvent.click(rejectBtn);
    const confirmBtn = screen.queryByRole("button", { name: /Confirm Reject/i });
    if (confirmBtn) {
      fireEvent.click(confirmBtn);
    }
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        `/api/runs/${RUN_ID}/approval`,
        expect.objectContaining({ method: "POST" }),
      );
    });
    expect(fetchMock).not.toHaveBeenCalledWith(`/api/runs/${RUN_ID}/publish`, expect.anything());
  });

  it("disables Approve and Reject when M4 execution failed", async () => {
    mockReviewEndpoints({ executionStatus: "failed", execState: "failed" });

    render(<ReviewsPage />);
    await waitFor(() => {
      expect(screen.getByText(/14 failed/)).toBeInTheDocument();
    });

    expect(screen.getByRole("button", { name: /^Approve$/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /^Reject$/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Create Pull Request/i })).toBeDisabled();
  });

  it("enforces hash-bound approval and publication eligibility rules", () => {
    const review = {
      run_id: RUN_ID,
      repository_id: REPO_ID,
      commit_sha: COMMIT,
      run_status: "completed" as const,
      patch_sha256: PATCH_SHA,
      execution: {
        run_id: RUN_ID,
        repository_id: REPO_ID,
        commit_sha: COMMIT,
        patch_sha256: PATCH_SHA,
        status: "succeeded" as const,
        patch_application_status: "applied",
        test_command_id: "pytest",
        test_command: ["python3", "-m", "pytest"],
        test_exit_code: 0,
        execution_status: "passed",
        duration_seconds: 0.5,
        failure_category: "none",
        error_code: null,
        error_message: null,
        cleanup_status: "cleaned",
        stdout_excerpt: "16 passed",
        stderr_excerpt: "",
        created_at: "2026-12-08T18:00:00Z",
        updated_at: "2026-12-08T18:00:01Z",
      },
      approval: {
        run_id: RUN_ID,
        approval_id: "approval-1",
        repository_id: REPO_ID,
        base_branch: "main",
        base_commit_sha: COMMIT,
        patch_sha256: PATCH_SHA,
        changed_files: ["pytest_repeat.py"],
        status: "approved" as const,
        decision: "approved",
        actor: "operator",
        comment: "",
        decided_at: "2026-12-08T18:01:00Z",
        expires_at: new Date(Date.now() + 3600_000).toISOString(),
        stale_reason: null,
      },
      publication: null,
    };

    const detail = {
      run_id: RUN_ID,
      repository_id: REPO_ID,
      commit_sha: COMMIT,
      issue_title: "Organize pytest arguments into a group",
      issue_url: null,
      status: "completed" as const,
      workflow_status: "success" as const,
      attempts: 1,
      error_code: null,
      error_message: null,
      failure_reason: null,
      issue_analysis: null,
      evidence: [],
      investigation: null,
      plan: null,
      patch: { unified_diff: "diff", rationale: "r" },
      validation: { valid: true, errors: [], changed_paths: ["pytest_repeat.py"] },
      review_only: false,
      created_at: "2026-12-08T18:00:00Z",
      updated_at: "2026-12-08T18:00:01Z",
    };

    expect(getApprovalEligibility(null, review).eligible).toBe(false);
    expect(getPublicationEligibility(detail, review).eligible).toBe(true);
    expect(
      getPublicationEligibility(detail, {
        ...review,
        approval: { ...review.approval, status: "stale" },
      }).eligible,
    ).toBe(false);
  });

  it("hydrates CSRF token from /api/auth/me after hard refresh and sends X-CSRF-Token on publishPatchRun", async () => {
    setCachedCsrfToken(null);
    const seenHeaders: Record<string, string>[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/auth/me") {
        return jsonResponse({
          authenticated: true,
          user_id: "u1",
          github_login: "alice",
          connection_status: "connected",
          csrf_token: "csrf-fresh-token",
          installations: [],
          github_app_configured: true,
          local_dev_auth_enabled: false,
        });
      }
      if (url === `/api/runs/${RUN_ID}/publish`) {
        seenHeaders.push((init?.headers as Record<string, string>) ?? {});
        return jsonResponse({
          publication_id: "pub-1",
          run_id: RUN_ID,
          approval_id: "app-1",
          repository_id: REPO_ID,
          branch_name: "repofixer/run-1a57af67",
          commit_sha: "b".repeat(40),
          pr_url: "https://github.com/owner/repo/pull/1",
          pr_number: 1,
          status: "completed",
        });
      }
      return jsonResponse({}, 404);
    });

    const pub = await publishPatchRun(RUN_ID, {
      expected_approval_id: "app-1",
      expected_patch_sha256: PATCH_SHA,
      expected_base_commit_sha: COMMIT,
    });
    expect(pub.status).toBe("completed");
    expect(seenHeaders).toHaveLength(1);
    expect(seenHeaders[0]?.["X-CSRF-Token"]).toBe("csrf-fresh-token");
  });
});
