import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { PreflightPanel } from "@/components/preflight-panel";

describe("PreflightPanel", () => {
  it("renders baseline_failed state with acknowledge button", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/preflight")) {
        return new Response(
          JSON.stringify({
            profile: {
              preflight_id: "p1",
              repository_id: "r1",
              commit_sha: "a".repeat(40),
              detected_python_version: "3.12",
              selected_python_version: "3.12",
              docker_image: "python:3.12-slim",
              project_root: ".",
              candidate_project_roots: ["."],
              candidate_python_versions: ["3.12"],
              manifests_found: ["requirements.txt"],
              dependency_fingerprint: "fp1234",
              selected_test_command_id: "pytest",
              candidate_test_commands: ["pytest"],
              baseline_status: "failed",
              baseline_passing_tests: [],
              baseline_failing_tests: ["tests/test_old.py::test_broken"],
              baseline_acknowledged: false,
              baseline_stdout_excerpt: "",
              env_cache_key: "cache12345678",
              status: "baseline_failed",
              pending_decisions: [],
              pending_action_approval_ids: [],
              error_code: "baseline_tests_failed",
              error_message: "1 baseline test(s) failed on clean base commit.",
            },
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    });

    render(<PreflightPanel repositoryId="r1" />);
    await waitFor(() => {
      expect(screen.getByText("Baseline Failed")).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Acknowledge & Mark Ready/i })).toBeInTheDocument();
  });

  it("renders failed badge instead of HITL Pending when network provisioning is disabled", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/preflight")) {
        return new Response(
          JSON.stringify({
            profile: {
              preflight_id: "p2",
              repository_id: "r2",
              commit_sha: "b".repeat(40),
              detected_python_version: "3.12",
              selected_python_version: "3.12",
              docker_image: "python:3.12-slim",
              project_root: ".",
              candidate_project_roots: ["."],
              candidate_python_versions: [],
              manifests_found: [],
              dependency_fingerprint: "fp5678",
              selected_test_command_id: null,
              candidate_test_commands: [],
              baseline_status: "not_run",
              baseline_passing_tests: [],
              baseline_failing_tests: [],
              baseline_acknowledged: false,
              baseline_stdout_excerpt: "",
              env_cache_key: null,
              status: "failed",
              pending_decisions: [],
              pending_action_approval_ids: [],
              error_code: "network_provisioning_disabled",
              error_message:
                "Required dependencies are unavailable offline and network provisioning is disabled (ALLOW_DEPENDENCY_NETWORK_PROVISIONING=false).",
            },
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    });

    render(<PreflightPanel repositoryId="r2" />);
    await waitFor(() => {
      expect(screen.getByText("Preflight Failed")).toBeInTheDocument();
    });
    expect(screen.queryByText("HITL Pending")).not.toBeInTheDocument();
    expect(screen.getByText(/ALLOW_DEPENDENCY_NETWORK_PROVISIONING=false/i)).toBeInTheDocument();
  });

  it("renders pending HITL approval package details and Approve & Resume button", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/preflight")) {
        return new Response(
          JSON.stringify({
            profile: {
              preflight_id: "p3",
              repository_id: "r3",
              commit_sha: "c".repeat(40),
              detected_python_version: "3.12",
              selected_python_version: "3.12",
              docker_image: "python:3.12-slim",
              project_root: ".",
              candidate_project_roots: ["."],
              candidate_python_versions: [],
              manifests_found: ["requirements.txt"],
              dependency_fingerprint: "fp9999",
              selected_test_command_id: "pytest",
              candidate_test_commands: ["pytest"],
              baseline_status: "not_run",
              baseline_passing_tests: [],
              baseline_failing_tests: [],
              baseline_acknowledged: false,
              baseline_stdout_excerpt: "",
              env_cache_key: null,
              status: "provisioning",
              pending_decisions: [],
              pending_action_approval_ids: ["act-1"],
              error_code: null,
              error_message: null,
            },
          }),
          { status: 200 },
        );
      }
      return new Response(
        JSON.stringify({
          items: [
            {
              action_approval_id: "act-1",
              repository_id: "r3",
              execution_context_id: "ctx-1",
              commit_sha: "c".repeat(40),
              action_type: "dependency_download",
              requested_action: "Download 1 pinned wheel(s) from PyPI",
              purpose: "Provision test runtime dependencies",
              dependencies: [
                {
                  name: "Flask",
                  normalized_name: "flask",
                  version_spec: "==3.1.3",
                  source: "requirements.txt",
                  hashes: ["sha256:abcdef1234567890"],
                  purpose: "runtime",
                  resolved_version: "3.1.3",
                  wheel_sha256: "abcdef1234567890",
                  provenance_status: "unavailable",
                },
              ],
              network_targets: ["pypi.org:443", "files.pythonhosted.org:443"],
              docker_image: null,
              command: [],
              binding_digest: "d".repeat(64),
              status: "pending",
              actor: null,
              comment: null,
              created_at: "2026-12-20T00:00:00Z",
              expires_at: "2026-12-21T00:00:00Z",
              decided_at: null,
              revoked_at: null,
              consumed_at: null,
            },
          ],
        }),
        { status: 200 },
      );
    });

    render(<PreflightPanel repositoryId="r3" />);
    await waitFor(() => {
      expect(screen.getByText("HITL Pending")).toBeInTheDocument();
    });
    expect(screen.getByText("flask==3.1.3")).toBeInTheDocument();
    expect(screen.getByText(/pypi\.org:443/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Approve & Resume/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Reject/i })).toBeInTheDocument();
  });
});
