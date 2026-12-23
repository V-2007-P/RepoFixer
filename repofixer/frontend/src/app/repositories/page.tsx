"use client";

import * as React from "react";
import { FolderGit2, RefreshCw, Trash2 } from "lucide-react";
import { GitHubConnectionPanel } from "@/components/github-connection-panel";
import { PreflightPanel } from "@/components/preflight-panel";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { EmptyState, ErrorState, LoadingState } from "@/components/ui/state-views";
import { StatusBadge, type StatusTone } from "@/components/ui/status-badge";
import {
  ApiClientError,
  connectRepository,
  deleteRepository,
  getRepositoryCompatibility,
  getRepositoryStatus,
  listRepositories,
  reindexRepository,
  type IndexingJobStatus,
  type OverallCompatibilityStatus,
  type RepositorySummary,
} from "@/lib/repositories-client";

const ACTIVE_JOB_STATES = new Set<IndexingJobStatus>([
  "queued",
  "cloning",
  "parsing",
  "embedding",
  "indexing",
]);

function statusTone(repo: RepositorySummary): { label: string; tone: StatusTone } {
  const jobStatus = repo.latest_job?.status;
  const effective = jobStatus ?? repo.status;
  switch (effective) {
    case "ready":
      return { label: "Ready", tone: "success" };
    case "failed":
    case "cancelled":
      return { label: effective === "cancelled" ? "Cancelled" : "Failed", tone: "error" };
    case "queued":
    case "cloning":
    case "parsing":
    case "embedding":
    case "indexing":
      return { label: effective.charAt(0).toUpperCase() + effective.slice(1), tone: "info" };
    default:
      return { label: "Pending", tone: "neutral" };
  }
}

function compatibilityTone(status: OverallCompatibilityStatus): { label: string; tone: StatusTone } {
  switch (status) {
    case "ready":
      return { label: "Compatible", tone: "success" };
    case "partially_supported":
      return { label: "Partial Support", tone: "warning" };
    default:
      return { label: "Unsupported", tone: "error" };
  }
}

export default function RepositoriesPage() {
  const [repos, setRepos] = React.useState<RepositorySummary[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [loadError, setLoadError] = React.useState<string | null>(null);

  const [url, setUrl] = React.useState("");
  const [branch, setBranch] = React.useState("");
  const [submitting, setSubmitting] = React.useState(false);
  const [formError, setFormError] = React.useState<string | null>(null);
  const [busyId, setBusyId] = React.useState<string | null>(null);
  const [authError, setAuthError] = React.useState<string | null>(null);

  React.useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const err = params.get("auth_error");
    if (err) {
      setAuthError(err);
    }
  }, []);

  const fetchList = React.useCallback(async () => {
    try {
      const items = await listRepositories();
      setRepos(items);
      setLoadError(null);
    } catch (err) {
      setLoadError(
        err instanceof ApiClientError ? err.message : "Unable to load repositories.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void fetchList();
  }, [fetchList]);

  const activeRepoIds = React.useMemo(
    () =>
      repos
        .filter((repo) => repo.latest_job && ACTIVE_JOB_STATES.has(repo.latest_job.status))
        .map((repo) => repo.repository_id),
    [repos],
  );

  React.useEffect(() => {
    if (activeRepoIds.length === 0) return;
    const timer = window.setInterval(async () => {
      try {
        const updates = await Promise.all(
          activeRepoIds.map(async (id) => ({ id, job: await getRepositoryStatus(id) })),
        );
        setRepos((prev) =>
          prev.map((repo) => {
            const found = updates.find((u) => u.id === repo.repository_id);
            if (!found) return repo;
            return {
              ...repo,
              status:
                found.job.status === "ready"
                  ? "ready"
                  : found.job.status === "failed" && !repo.current_commit_sha
                    ? "failed"
                    : repo.status,
              current_commit_sha:
                found.job.status === "ready"
                  ? found.job.resolved_commit_sha
                  : repo.current_commit_sha,
              latest_job: found.job,
            };
          }),
        );
      } catch {
        // Polling retries on next interval unless component unmounts
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeRepoIds]);

  const handleConnect = async (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = url.trim();
    if (!trimmed) {
      setFormError("Enter a public HTTPS GitHub repository URL.");
      return;
    }
    setSubmitting(true);
    setFormError(null);
    try {
      const created = await connectRepository(trimmed, branch);
      setRepos((prev) => [
        created,
        ...prev.filter((item) => item.repository_id !== created.repository_id),
      ]);
      setUrl("");
      setBranch("");
    } catch (err) {
      setFormError(
        err instanceof ApiClientError ? err.message : "Failed to connect repository.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleReindex = async (repositoryId: string) => {
    setBusyId(repositoryId);
    setFormError(null);
    try {
      const job = await reindexRepository(repositoryId);
      setRepos((prev) =>
        prev.map((repo) =>
          repo.repository_id === repositoryId
            ? { ...repo, status: "indexing", latest_job: job }
            : repo,
        ),
      );
    } catch (err) {
      setFormError(err instanceof ApiClientError ? err.message : "Failed to start indexing.");
    } finally {
      setBusyId(null);
    }
  };

  const handleCheckCompatibility = async (repositoryId: string, refresh = false) => {
    setBusyId(repositoryId);
    setFormError(null);
    try {
      const compat = await getRepositoryCompatibility(repositoryId, refresh);
      setRepos((prev) =>
        prev.map((repo) =>
          repo.repository_id === repositoryId ? { ...repo, compatibility: compat } : repo,
        ),
      );
    } catch (err) {
      setFormError(
        err instanceof ApiClientError ? err.message : "Failed to check repository compatibility.",
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (repositoryId: string) => {
    setBusyId(repositoryId);
    setFormError(null);
    try {
      await deleteRepository(repositoryId);
      setRepos((prev) => prev.filter((repo) => repo.repository_id !== repositoryId));
    } catch (err) {
      setFormError(
        err instanceof ApiClientError ? err.message : "Failed to disconnect repository.",
      );
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section aria-labelledby="workspace-heading" className="flex flex-col gap-8">
      <div className="flex flex-col gap-2 border-b border-[var(--border-subtle)] pb-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2
            id="workspace-heading"
            className="text-base font-semibold tracking-tight text-[var(--fg-primary)]"
          >
            Repositories
          </h2>
          <p className="mt-1 text-[13px] text-[var(--fg-secondary)]">
            Public GitHub repository acquisition, AST symbol extraction, and hybrid search indexing.
          </p>
        </div>
        <StatusBadge
          label={repos.length === 0 ? "No Repositories" : `${repos.length} Connected`}
          tone={repos.length === 0 ? "neutral" : "info"}
        />
      </div>

      <GitHubConnectionPanel
        authError={authError}
        onSelectRepoUrl={(selectedUrl, selectedBranch) => {
          setUrl(selectedUrl);
          if (selectedBranch) setBranch(selectedBranch);
        }}
      />

      <form onSubmit={handleConnect} className="flex flex-col gap-3">
        <div className="grid gap-3 sm:grid-cols-[1fr_160px_auto] sm:items-end">
          <Input
            label="Public GitHub URL"
            placeholder="https://github.com/owner/repository"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            mono
            disabled={submitting}
          />
          <Input
            label="Branch (optional)"
            placeholder="main"
            value={branch}
            onChange={(e) => setBranch(e.target.value)}
            mono
            disabled={submitting}
          />
          <Button type="submit" variant="primary" disabled={submitting}>
            {submitting ? "Connecting…" : "Connect Repository"}
          </Button>
        </div>
        <p className="text-xs text-[var(--fg-muted)]">
          When external embedding is enabled (ALLOW_EXTERNAL_CODE_EMBEDDING=true), secret-screened
          Python code chunks are sent to Google Gemini for vector indexing.
        </p>
        {formError ? <ErrorState title="Repository action failed" message={formError} /> : null}
      </form>

      {loading ? (
        <LoadingState label="Loading connected repositories…" />
      ) : loadError ? (
        <ErrorState
          title="Backend connection unavailable"
          message={loadError}
          action={
            <Button variant="secondary" size="sm" onClick={() => void fetchList()}>
              Retry
            </Button>
          }
        />
      ) : repos.length === 0 ? (
        <EmptyState
          icon={<FolderGit2 className="h-4 w-4" aria-hidden="true" />}
          title="No repositories connected"
          description="Connect a public GitHub repository above to inspect indexed Python modules, commit revisions, and retrieval readiness."
        />
      ) : (
        <div className="divide-y divide-[var(--border-subtle)] border-y border-[var(--border-subtle)]">
          {repos.map((repo) => {
            const badge = statusTone(repo);
            const job = repo.latest_job;
            const compat = repo.compatibility ?? null;
            const compatBadge = compat ? compatibilityTone(compat.report.status) : null;
            const isActive = Boolean(job && ACTIVE_JOB_STATES.has(job.status));
            const isBusy = busyId === repo.repository_id;
            return (
              <div
                key={repo.repository_id}
                className="flex flex-col gap-3 py-4 sm:flex-row sm:items-start sm:justify-between"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-[13px] font-medium text-[var(--fg-primary)]">
                      {repo.full_name}
                    </span>
                    <StatusBadge label={badge.label} tone={badge.tone} />
                    {compatBadge ? (
                      <StatusBadge label={compatBadge.label} tone={compatBadge.tone} />
                    ) : null}
                    {compat ? (
                      <StatusBadge
                        label={compat.report.m4_ready ? "M4 Ready" : "M4 Blocked"}
                        tone={compat.report.m4_ready ? "success" : "warning"}
                      />
                    ) : null}
                    {repo.current_commit_sha ? (
                      <span className="font-mono text-[11px] text-[var(--fg-muted)]">
                        {repo.current_commit_sha.slice(0, 8)}
                      </span>
                    ) : null}
                  </div>
                  <p className="mt-1 truncate font-mono text-xs text-[var(--fg-secondary)]">
                    {repo.canonical_url}
                  </p>
                  {job ? (
                    <p className="mt-1 text-xs text-[var(--fg-muted)]">
                      {job.error_message
                        ? job.error_message
                        : `${job.files_selected} Python files · ${job.chunks_count} chunks · ${job.parse_errors_count} parse errors`}
                    </p>
                  ) : null}

                  {compat ? (
                    <div className="mt-2.5 space-y-1.5 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs">
                      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[var(--fg-secondary)]">
                        <span>
                          <strong className="font-medium text-[var(--fg-primary)]">Languages:</strong>{" "}
                          {compat.profile.languages.length > 0
                            ? compat.profile.languages
                                .map((l) => `${l.name} (${l.percentage}%)`)
                                .join(", ")
                            : "None"}
                        </span>
                        <span>
                          <strong className="font-medium text-[var(--fg-primary)]">Frameworks:</strong>{" "}
                          {compat.profile.frameworks.length > 0
                            ? compat.profile.frameworks.join(", ")
                            : "None"}
                        </span>
                        <span>
                          <strong className="font-medium text-[var(--fg-primary)]">Manifests:</strong>{" "}
                          {compat.profile.dependency_manifests.length > 0
                            ? compat.profile.dependency_manifests.join(", ")
                            : "None"}
                        </span>
                        <span>
                          <strong className="font-medium text-[var(--fg-primary)]">Tests:</strong>{" "}
                          {compat.profile.test_frameworks.length > 0
                            ? compat.profile.test_frameworks.join(", ")
                            : "None"}
                        </span>
                      </div>
                      {compat.report.blocking_reasons.length > 0 ? (
                        <p className="text-[var(--status-warning)]">
                          Blocking: {compat.report.blocking_reasons.join(" ")}
                        </p>
                      ) : null}
                      {compat.report.remediation_hints.length > 0 ? (
                        <p className="text-[var(--fg-muted)]">
                          Hint: {compat.report.remediation_hints[0]}
                        </p>
                      ) : null}
                    </div>
                  ) : null}
                  <PreflightPanel
                    repositoryId={repo.repository_id}
                    disabled={isActive || isBusy || !repo.current_commit_sha}
                  />
                </div>

                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isActive || isBusy}
                    onClick={() => void handleCheckCompatibility(repo.repository_id, Boolean(compat))}
                  >
                    <span>{compat ? "Check Compat" : "Inspect Compatibility"}</span>
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isActive || isBusy}
                    onClick={() => void handleReindex(repo.repository_id)}
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Re-index</span>
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={isBusy}
                    onClick={() => void handleDelete(repo.repository_id)}
                    aria-label={`Disconnect ${repo.full_name}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
