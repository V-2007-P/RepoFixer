import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GitHubConnectionPanel } from "@/components/github-connection-panel";

describe("GitHubConnectionPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders Connect GitHub button when disconnected", async () => {
    vi.spyOn(global, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          authenticated: false,
          connection_status: "disconnected",
          installations: [],
          github_app_configured: true,
          local_dev_auth_enabled: false,
        }),
        { status: 200 },
      ),
    );

    render(<GitHubConnectionPanel />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Connect GitHub/i })).toBeInTheDocument();
    });
    expect(screen.getByText("Disconnected")).toBeInTheDocument();
  });

  it("renders connected user identity and installation repositories", async () => {
    vi.spyOn(global, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            authenticated: true,
            user_id: "u1",
            github_login: "alice",
            connection_status: "connected",
            csrf_token: "csrf-123",
            installations: [
              { installation_id: 9001, account_login: "alice", account_type: "User", status: "active" },
            ],
            github_app_configured: true,
            local_dev_auth_enabled: false,
          }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            connection_status: "connected",
            items: [
              {
                id: 1,
                full_name: "alice/sample-repo",
                private: true,
                default_branch: "main",
                html_url: "https://github.com/alice/sample-repo",
                clone_url: "https://github.com/alice/sample-repo.git",
              },
            ],
          }),
          { status: 200 },
        ),
      );

    render(<GitHubConnectionPanel />);
    await waitFor(() => {
      expect(screen.getByText("@alice")).toBeInTheDocument();
      expect(screen.getByText("alice/sample-repo")).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Disconnect/i })).toBeInTheDocument();
  });

  it("shows actionable setup guide and surfaces backend error when GitHub App is unconfigured", async () => {
    vi.spyOn(global, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            authenticated: false,
            connection_status: "disconnected",
            installations: [],
            github_app_configured: false,
            local_dev_auth_enabled: true,
          }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            detail: { code: "github_app_unconfigured", message: "GitHub App is not configured." },
          }),
          { status: 503 },
        ),
      );

    render(<GitHubConnectionPanel />);
    const btn = await screen.findByRole("button", { name: /Connect GitHub/i });
    expect(btn).not.toBeDisabled();
    expect(screen.getByText(/GitHub App credentials are not configured on the backend/i)).toBeInTheDocument();
    expect(screen.getByText("GITHUB_APP_ID")).toBeInTheDocument();

    fireEvent.click(btn);
    await waitFor(() => {
      expect(screen.getByText("GitHub App is not configured.")).toBeInTheDocument();
    });
  });
});
