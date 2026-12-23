import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import RepositoriesPage from "@/app/repositories/page";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("RepositoriesPage", () => {
  it("renders loading state then repository listing with compatibility indicators", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("/api/auth/me")) {
        return jsonResponse({
          authenticated: false,
          connection_status: "disconnected",
          installations: [],
          github_app_configured: true,
          local_dev_auth_enabled: true,
        });
      }
      if (url.includes("/preflight")) {
        return jsonResponse({ profile: null });
      }
      if (url.includes("/api/action-approvals")) {
        return jsonResponse({ items: [] });
      }
      return jsonResponse({
        items: [
          {
            repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
            full_name: "pytest-dev/pytest-repeat",
            canonical_url: "https://github.com/pytest-dev/pytest-repeat.git",
            default_branch: "main",
            current_commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
            status: "ready",
            latest_job: {
              job_id: "job-1",
              repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
              status: "ready",
              resolved_commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
              files_selected: 2,
              parse_errors_count: 0,
              chunks_count: 19,
              skipped_secrets_count: 0,
              error_code: null,
              error_message: null,
              created_at: "2026-12-08T14:46:03Z",
              updated_at: "2026-12-08T14:46:11Z",
            },
            compatibility: {
              repository_id: "e88484a9-fbdd-4c8e-81e8-b6f9d65cf965",
              commit_sha: "a84eaa91965a00af03d8c3576e5b0f32114a06c8",
              profile: {
                languages: [{ name: "Python", file_count: 2, byte_count: 13124, percentage: 100 }],
                language_distribution: { Python: 100 },
                frameworks: [],
                dependency_manifests: ["pyproject.toml"],
                package_managers: ["pip"],
                test_frameworks: ["pytest"],
                test_config_files: ["tox.ini"],
                layout_indicators: ["has_python_files"],
                risk_indicators: [],
                confidence: "high",
                evidence: ["2 Python file(s)"],
              },
              report: {
                status: "ready",
                language_detection: "supported",
                code_analysis: "supported",
                patch_generation: "supported",
                test_execution: "supported",
                supported_capabilities: ["Python"],
                unsupported_capabilities: [],
                missing_requirements: [],
                m4_ready: true,
                detected_execution_strategy: "pytest",
                diagnostics: ["Ready"],
                blocking_reasons: [],
                remediation_hints: [],
              },
              analyzed_at: "2026-12-08T14:46:28Z",
            },
            created_at: "2026-12-08T14:46:03Z",
            updated_at: "2026-12-08T14:46:11Z",
          },
        ],
      });
    });

    render(<RepositoriesPage />);
    expect(fetchMock).toHaveBeenCalledWith("/api/repositories", expect.anything());
    await waitFor(() => {
      expect(screen.getByText("pytest-dev/pytest-repeat")).toBeInTheDocument();
    });
    expect(screen.getByText("Compatible")).toBeInTheDocument();
    expect(screen.getByText("M4 Ready")).toBeInTheDocument();
  });

  it("displays API error state when repository listing fails", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("/api/auth/me")) {
        return jsonResponse({
          authenticated: false,
          connection_status: "disconnected",
          installations: [],
          github_app_configured: true,
          local_dev_auth_enabled: true,
        });
      }
      if (url.includes("/preflight")) {
        return jsonResponse({ profile: null });
      }
      if (url.includes("/api/action-approvals")) {
        return jsonResponse({ items: [] });
      }
      return jsonResponse({ detail: { code: "backend_down", message: "Backend unavailable" } }, 503);
    });

    render(<RepositoriesPage />);
    await waitFor(() => {
      expect(screen.getByText(/Backend unavailable/i)).toBeInTheDocument();
    });
  });
});
