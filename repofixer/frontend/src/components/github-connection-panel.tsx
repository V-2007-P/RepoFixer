"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, FolderGit2, Github, LogOut, RefreshCw, ShieldAlert, Unplug } from "lucide-react";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/ui/status-badge";
import {
  type AuthMeResponse,
  type InstallationRepositoryItem,
  disconnectGitHub,
  fetchAuthMe,
  fetchInstallationRepositories,
  logoutSession,
  startGitHubAuth,
  startGitHubInstall,
} from "@/lib/auth-client";

interface GitHubConnectionPanelProps {
  onSelectRepoUrl?: (repoUrl: string, branch?: string) => void;
  authError?: string | null;
}

export function GitHubConnectionPanel({ onSelectRepoUrl, authError }: GitHubConnectionPanelProps) {
  const [auth, setAuth] = useState<AuthMeResponse | null>(null);
  const [installRepos, setInstallRepos] = useState<InstallationRepositoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [redirecting, setRedirecting] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(authError ?? null);

  const loadState = useCallback(async () => {
    setLoading(true);
    try {
      const me = await fetchAuthMe();
      setAuth(me);
      if (me.authenticated && me.connection_status === "connected") {
        try {
          const repos = await fetchInstallationRepositories();
          setInstallRepos(repos.items);
        } catch {
          setInstallRepos([]);
        }
      } else {
        setInstallRepos([]);
      }
    } catch {
      setAuth(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadState();
  }, [loadState]);

  useEffect(() => {
    if (authError) {
      setError(authError);
    }
  }, [authError]);

  async function handleConnectGitHub() {
    setError(null);
    setRedirecting(true);
    try {
      const url = await startGitHubAuth("/repositories");
      window.location.assign(url);
    } catch (err) {
      setRedirecting(false);
      setError(err instanceof Error ? err.message : "Failed to start GitHub connection.");
    }
  }

  async function handleInstallApp() {
    setError(null);
    setRedirecting(true);
    try {
      const url = await startGitHubInstall("/repositories");
      window.location.assign(url);
    } catch (err) {
      setRedirecting(false);
      setError(err instanceof Error ? err.message : "Failed to start GitHub App installation.");
    }
  }

  async function handleDisconnect() {
    setError(null);
    setBusyAction("disconnect");
    try {
      await disconnectGitHub();
      await loadState();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to disconnect GitHub.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleLogout() {
    setError(null);
    setBusyAction("logout");
    try {
      await logoutSession();
      await loadState();
    } finally {
      setBusyAction(null);
    }
  }

  if (loading && !auth) {
    return (
      <section className="rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="flex items-center gap-2 text-[13px] text-[var(--fg-secondary)]">
          <RefreshCw className="h-4 w-4 animate-spin" aria-hidden="true" />
          Checking GitHub connection status...
        </div>
      </section>
    );
  }

  const status = auth?.connection_status ?? "disconnected";
  const badge =
    status === "connected"
      ? { label: "Connected", tone: "success" as const }
      : status === "pending_installation"
        ? { label: "Pending Installation", tone: "warning" as const }
        : status === "revoked"
          ? { label: "Access Revoked", tone: "error" as const }
          : { label: "Disconnected", tone: "neutral" as const };

  return (
    <section className="space-y-3 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Github className="h-4 w-4 text-[var(--fg-primary)]" aria-hidden="true" />
            <h3 className="text-[14px] font-semibold text-[var(--fg-primary)]">
              GitHub Account & App Connection
            </h3>
            <StatusBadge label={badge.label} tone={badge.tone} />
          </div>
          {auth?.authenticated ? (
            <p className="text-[12px] text-[var(--fg-secondary)]">
              Signed in as <span className="font-mono font-medium text-[var(--fg-primary)]">@{auth.github_login}</span>
              {auth.installations.length > 0
                ? ` · ${auth.installations.filter((i) => i.status === "active").length} active installation(s)`
                : ""}
            </p>
          ) : (
            <p className="text-[12px] text-[var(--fg-secondary)]">
              Connect your own GitHub account and install the RepoFixer GitHub App to access your repositories.
              {auth?.local_dev_auth_enabled && !auth?.github_app_configured
                ? " (Local developer bearer mode is active because GitHub App credentials are not configured yet.)"
                : ""}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!auth?.authenticated || status === "disconnected" ? (
            <Button
              variant="primary"
              size="sm"
              onClick={() => void handleConnectGitHub()}
              disabled={redirecting}
            >
              <Github className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              {redirecting ? "Redirecting to GitHub..." : "Connect GitHub"}
            </Button>
          ) : null}

          {auth?.authenticated && (status === "pending_installation" || status === "revoked") ? (
            <Button
              variant="primary"
              size="sm"
              onClick={() => void handleInstallApp()}
              disabled={redirecting}
            >
              <FolderGit2 className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              {redirecting
                ? "Redirecting..."
                : status === "revoked"
                  ? "Reinstall RepoFixer App"
                  : "Install RepoFixer App"}
            </Button>
          ) : null}

          {auth?.authenticated && status === "connected" ? (
            <>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void handleInstallApp()}
                disabled={redirecting}
              >
                Manage Repositories
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void handleDisconnect()}
                disabled={busyAction !== null}
              >
                <Unplug className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                {busyAction === "disconnect" ? "Disconnecting..." : "Disconnect"}
              </Button>
            </>
          ) : null}

          {auth?.authenticated ? (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => void handleLogout()}
              disabled={busyAction !== null}
            >
              <LogOut className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              Sign Out
            </Button>
          ) : null}
        </div>
      </div>

      {error ? (
        <div className="flex items-start gap-2 rounded-[var(--radius-sm)] border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-300">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      ) : null}

      {auth !== null && !auth.github_app_configured && (!auth.authenticated || status === "disconnected") ? (
        <div className="space-y-1.5 rounded-[var(--radius-sm)] border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[12px] text-amber-200">
          <div className="font-medium text-amber-300">GitHub App credentials are not configured on the backend</div>
          <p className="text-[11px] text-amber-200/90">
            To enable end-user GitHub sign-in and installation-scoped repository access, configure{" "}
            <code className="font-mono">GITHUB_APP_ID</code>, <code className="font-mono">GITHUB_APP_CLIENT_ID</code>,{" "}
            <code className="font-mono">GITHUB_APP_CLIENT_SECRET</code>,{" "}
            <code className="font-mono">GITHUB_APP_PRIVATE_KEY</code>, and{" "}
            <code className="font-mono">GITHUB_APP_SLUG</code> in <code className="font-mono">backend/.env</code>, with
            callback URL <code className="font-mono">http://localhost:3000/api/auth/github/callback</code> and setup URL{" "}
            <code className="font-mono">http://localhost:3000/api/auth/github/install/callback</code>, then restart the backend.
          </p>
        </div>
      ) : null}

      {auth?.authenticated && status === "revoked" ? (
        <div className="flex items-start gap-2 rounded-[var(--radius-sm)] border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[12px] text-amber-300">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Your GitHub App installation was removed or suspended. Reinstall the app to resume repository access.</span>
        </div>
      ) : null}

      {auth?.authenticated && status === "connected" && installRepos.length > 0 ? (
        <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
          <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
            <span>Authorized Installation Repositories ({installRepos.length})</span>
            <span className="flex items-center gap-1 text-emerald-400">
              <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
              Scoped to your installation
            </span>
          </div>
          <div className="grid gap-2 sm:grid-cols-2">
            {installRepos.slice(0, 8).map((repo) => (
              <div
                key={repo.id}
                className="flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-[12px]"
              >
                <div className="min-w-0">
                  <div className="truncate font-mono font-medium text-[var(--fg-primary)]">
                    {repo.full_name}
                  </div>
                  <div className="text-[11px] text-[var(--fg-muted)]">
                    {repo.private ? "Private" : "Public"} · {repo.default_branch}
                  </div>
                </div>
                {onSelectRepoUrl ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => onSelectRepoUrl(repo.html_url, repo.default_branch)}
                  >
                    Use
                  </Button>
                ) : null}
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
