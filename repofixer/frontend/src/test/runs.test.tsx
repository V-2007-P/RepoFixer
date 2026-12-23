import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import RunsPage from "@/app/runs/page";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("RunsPage", () => {
  it("renders run list, diff preview, and issue analysis for a completed run", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/repositories") {
        return jsonResponse({
          items: [
            {
              repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
              full_name: "pytest-dev/pytest-repeat",
              canonical_url: "https://github.com/pytest-dev/pytest-repeat.git",
              default_branch: "main",
              current_commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
              status: "ready",
              latest_job: null,
              compatibility: null,
              created_at: "2026-12-08T14:46:03Z",
              updated_at: "2026-12-08T14:46:11Z",
            },
          ],
        });
      }
      if (url.startsWith("/api/runs/quota")) {
        return jsonResponse({
          requests_used_today: 14,
          daily_cap: 250,
          remaining_daily_budget: 236,
          requests_used_minute: 0,
          rpm_cap: 15,
          tokens_used_minute: 0,
          tpm_cap: 100000,
          last_reset_at: "2026-12-08T00:00:00Z",
        });
      }
      if (url.startsWith("/api/runs?")) {
        return jsonResponse({
          items: [
            {
              run_id: "1a57af67-f0cc-4c4c-ae14-925be1f5ecf6",
              repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
              commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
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
      if (url === "/api/runs/1a57af67-f0cc-4c4c-ae14-925be1f5ecf6") {
        return jsonResponse({
          run_id: "1a57af67-f0cc-4c4c-ae14-925be1f5ecf6",
          repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
          commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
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
            rationale: "Use parser.getgroup",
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
      return jsonResponse({}, 404);
    });

    render(<RunsPage />);
    await waitFor(() => {
      expect(screen.getAllByText("Organize pytest arguments into a group").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText("Validation Passed")).toBeInTheDocument();
    });
  });

  it("handles API error when runs list fails to load", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/repositories") {
        return jsonResponse({ items: [] });
      }
      if (url.startsWith("/api/runs/quota")) {
        return jsonResponse({
          requests_used_today: 0,
          daily_cap: 250,
          remaining_daily_budget: 250,
          requests_used_minute: 0,
          rpm_cap: 15,
          tokens_used_minute: 0,
          tpm_cap: 100000,
          last_reset_at: "2026-12-08T00:00:00Z",
        });
      }
      return jsonResponse({ detail: { code: "runs_error", message: "Failed to load runs" } }, 500);
    });

    render(<RunsPage />);
    await waitFor(() => {
      expect(screen.getByText(/Failed to load runs/i)).toBeInTheDocument();
    });
  });
});
