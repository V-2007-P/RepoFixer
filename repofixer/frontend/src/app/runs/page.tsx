"use client";

import * as React from "react";
import { Activity, RefreshCw, ShieldAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { EmptyState, ErrorState, LoadingState } from "@/components/ui/state-views";
import { StatusBadge, type StatusTone } from "@/components/ui/status-badge";
import { Tabs } from "@/components/ui/tabs";
import { ApiClientError, listRepositories, type RepositorySummary } from "@/lib/repositories-client";
import {
  createPatchRun,
  getGenerationQuota,
  getPatchRun,
  listPatchRuns,
  RunApiError,
  type GenerationUsageSummary,
  type PatchRunDetailResponse,
  type PatchRunStatus,
  type PatchRunSummary,
} from "@/lib/runs-client";
import { pollRunsSnapshot } from "@/lib/runs-polling";

const ACTIVE_RUN_STATES = new Set<PatchRunStatus>(["queued", "running"]);
const MAX_POLL_CYCLES = 60;
const DETAIL_TABS = [
  { id: "diff", label: "Diff Preview" },
  { id: "plan", label: "Plan & Evidence" },
  { id: "analysis", label: "Issue Analysis" },
] as const;

function runStatusBadge(run: { status: PatchRunStatus; workflow_status: string | null }): {
  label: string;
  tone: StatusTone;
} {
  if (run.status === "queued") return { label: "Queued", tone: "info" };
  if (run.status === "running") return { label: "Running", tone: "info" };
  if (run.status === "failed") return { label: "Failed", tone: "error" };
  if (run.workflow_status === "success") return { label: "Completed", tone: "success" };
  return { label: run.workflow_status ?? "Completed", tone: "warning" };
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function renderUnifiedDiff(diff: string) {
  return diff.split("\n").map((line, index) => {
    let lineClass = "text-[var(--fg-secondary)]";
    if (line.startsWith("+") && !line.startsWith("+++")) {
      lineClass = "bg-emerald-500/10 text-emerald-400";
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      lineClass = "bg-rose-500/10 text-rose-400";
    } else if (line.startsWith("@@")) {
      lineClass = "bg-sky-500/10 text-sky-400";
    } else if (line.startsWith("diff --git") || line.startsWith("---") || line.startsWith("+++")) {
      lineClass = "font-semibold text-[var(--fg-primary)]";
    }
    return (
      <div key={index} className={`px-3 py-0.5 font-mono text-[12px] leading-5 whitespace-pre ${lineClass}`}>
        {line || " "}
      </div>
    );
  });
}

export default function AgentRunsPage() {
  const [repos, setRepos] = React.useState<RepositorySummary[]>([]);
  const [runs, setRuns] = React.useState<PatchRunSummary[]>([]);
  const [quota, setQuota] = React.useState<GenerationUsageSummary | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [loadError, setLoadError] = React.useState<string | null>(null);

  const [selectedRepoId, setSelectedRepoId] = React.useState("");
  const [title, setTitle] = React.useState("");
  const [description, setDescription] = React.useState("");
  const [labelsInput, setLabelsInput] = React.useState("");
  const [issueUrl, setIssueUrl] = React.useState("");
  const [submitting, setSubmitting] = React.useState(false);
  const [formError, setFormError] = React.useState<string | null>(null);

  const [selectedRunId, setSelectedRunId] = React.useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = React.useState<PatchRunDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = React.useState(false);
  const [detailError, setDetailError] = React.useState<string | null>(null);
  const [activeTab, setActiveTab] = React.useState<string>("diff");

  const pollCountRef = React.useRef(0);
  const pollingInFlightRef = React.useRef(false);
  const selectedRunIdRef = React.useRef<string | null>(selectedRunId);
  selectedRunIdRef.current = selectedRunId;

  const readyRepos = React.useMemo(
    () => repos.filter((repo) => repo.status === "ready"),
    [repos],
  );

  const repoNameById = React.useMemo(() => {
    const map = new Map<string, string>();
    for (const repo of repos) {
      map.set(repo.repository_id, repo.full_name);
    }
    return map;
  }, [repos]);

  const refreshAll = React.useCallback(async () => {
    try {
      const [repoItems, runItems, quotaInfo] = await Promise.all([
        listRepositories(),
        listPatchRuns(),
        getGenerationQuota().catch(() => null),
      ]);
      setRepos(repoItems);
      setRuns(runItems);
      if (quotaInfo) setQuota(quotaInfo);
      setLoadError(null);
      setSelectedRepoId((prev) => {
        if (prev && repoItems.some((r) => r.repository_id === prev && r.status === "ready")) {
          return prev;
        }
        return repoItems.find((r) => r.status === "ready")?.repository_id ?? "";
      });
      setSelectedRunId((prev) => prev ?? runItems[0]?.run_id ?? null);
    } catch (err) {
      setLoadError(
        err instanceof RunApiError || err instanceof ApiClientError
          ? err.message
          : "Unable to load patch runs.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const loadRunDetail = React.useCallback(async (runId: string, signal?: AbortSignal) => {
    setDetailLoading(true);
    setDetailError(null);
    try {
      const detail = await getPatchRun(runId, signal);
      if (signal?.aborted || selectedRunIdRef.current !== runId) return;
      setSelectedDetail(detail);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (signal?.aborted || selectedRunIdRef.current !== runId) return;
      setDetailError(
        err instanceof RunApiError || err instanceof ApiClientError
          ? err.message
          : "Unable to load run details.",
      );
    } finally {
      if (!signal?.aborted && selectedRunIdRef.current === runId) {
        setDetailLoading(false);
      }
    }
  }, []);

  React.useEffect(() => {
    if (!selectedRunId) {
      setSelectedDetail(null);
      setDetailError(null);
      setDetailLoading(false);
      return;
    }
    const controller = new AbortController();
    void loadRunDetail(selectedRunId, controller.signal);
    return () => controller.abort();
  }, [selectedRunId, loadRunDetail]);

  const hasActiveRuns = React.useMemo(
    () => runs.some((run) => ACTIVE_RUN_STATES.has(run.status)),
    [runs],
  );

  React.useEffect(() => {
    if (!hasActiveRuns) {
      pollCountRef.current = 0;
      return;
    }
    const controller = new AbortController();
    const targetRunId = selectedRunId;
    const timer = window.setInterval(async () => {
      if (pollingInFlightRef.current || controller.signal.aborted) return;
      if (pollCountRef.current >= MAX_POLL_CYCLES) {
        window.clearInterval(timer);
        return;
      }
      pollingInFlightRef.current = true;
      pollCountRef.current += 1;
      try {
        const snapshot = await pollRunsSnapshot({
          targetRunId,
          getCurrentSelectedRunId: () => selectedRunIdRef.current,
          signal: controller.signal,
          fetchRuns: listPatchRuns,
          fetchQuota: getGenerationQuota,
          fetchDetail: getPatchRun,
        });
        if (!snapshot || controller.signal.aborted) return;
        if (snapshot.detail && snapshot.detailRunId === selectedRunIdRef.current) {
          setSelectedDetail(snapshot.detail);
        }
        setRuns(snapshot.runs);
        if (snapshot.quota) setQuota(snapshot.quota);
      } catch {
        // Retry on next interval
      } finally {
        pollingInFlightRef.current = false;
      }
    }, 2500);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [hasActiveRuns, selectedRunId]);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setFormError(null);

    if (!selectedRepoId) {
      setFormError("Select an indexed (ready) repository before starting a run.");
      return;
    }
    const trimmedTitle = title.trim();
    const trimmedDescription = description.trim();
    if (!trimmedTitle) {
      setFormError("Issue title is required.");
      return;
    }
    if (!trimmedDescription) {
      setFormError("Issue description is required.");
      return;
    }
    if (trimmedDescription.length > 12_000) {
      setFormError("Issue description must be 12,000 characters or fewer.");
      return;
    }
    const trimmedUrl = issueUrl.trim();
    if (trimmedUrl && (!trimmedUrl.startsWith("https://github.com/") || /\s/.test(trimmedUrl))) {
      setFormError("Issue URL must start with https://github.com/ and contain no whitespace.");
      return;
    }

    const labels = labelsInput
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .slice(0, 20);

    setSubmitting(true);
    try {
      const created = await createPatchRun(selectedRepoId, {
        title: trimmedTitle,
        description: trimmedDescription,
        labels,
        issueUrl: trimmedUrl || undefined,
      });
      setTitle("");
      setDescription("");
      setLabelsInput("");
      setIssueUrl("");
      setRuns((prev) => {
        const filtered = prev.filter((item) => item.run_id !== created.run_id);
        return [created, ...filtered];
      });
      setSelectedRunId(created.run_id);
      const quotaInfo = await getGenerationQuota().catch(() => null);
      if (quotaInfo) setQuota(quotaInfo);
    } catch (err) {
      if (err instanceof RunApiError && err.retryAfterSeconds) {
        setFormError(`${err.message} Retry in ${err.retryAfterSeconds}s.`);
      } else if (err instanceof RunApiError || err instanceof ApiClientError) {
        setFormError(err.message);
      } else {
        setFormError("Unable to start patch-generation run.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--border-subtle)] pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-[18px] font-semibold tracking-tight text-[var(--fg-primary)]">
              Agent Runs
            </h1>
            <StatusBadge label="Preview Only" tone="warning" />
          </div>
          <p className="mt-1 text-[13px] text-[var(--fg-secondary)]">
            Generate grounded candidate patches for indexed repositories. Outputs remain read-only previews until M5 human approval.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {quota ? (
            <div
              aria-label="Generation quota summary"
              className="flex flex-wrap items-center gap-3 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-[12px] text-[var(--fg-secondary)]"
            >
              <span>
                Daily budget:{" "}
                <strong className="font-mono text-[var(--fg-primary)]">
                  {quota.remaining_daily_budget}/{quota.daily_cap}
                </strong>
              </span>
              <span aria-hidden="true" className="text-[var(--border-strong)]">|</span>
              <span>
                RPM:{" "}
                <strong className="font-mono text-[var(--fg-primary)]">
                  {quota.requests_used_minute}/{quota.rpm_cap}
                </strong>
              </span>
              <span aria-hidden="true" className="text-[var(--border-strong)]">|</span>
              <span>
                TPM:{" "}
                <strong className="font-mono text-[var(--fg-primary)]">
                  {quota.tokens_used_minute.toLocaleString()}/{quota.tpm_cap.toLocaleString()}
                </strong>
              </span>
            </div>
          ) : null}
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => void refreshAll()}
            disabled={loading}
          >
            <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
            Refresh
          </Button>
        </div>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4"
      >
        <div className="grid gap-4 md:grid-cols-2">
          <label className="block space-y-1.5">
            <span className="text-[12px] font-medium text-[var(--fg-secondary)]">
              Indexed Repository
            </span>
            <select
              aria-label="Indexed Repository"
              value={selectedRepoId}
              onChange={(e) => setSelectedRepoId(e.target.value)}
              disabled={submitting || readyRepos.length === 0}
              className="h-9 w-full rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--bg-canvas)] px-3 text-[13px] text-[var(--fg-primary)] focus:border-[var(--accent)] focus:outline-none disabled:opacity-50"
            >
              {readyRepos.length === 0 ? (
                <option value="">No ready repositories available</option>
              ) : (
                readyRepos.map((repo) => (
                  <option key={repo.repository_id} value={repo.repository_id}>
                    {repo.full_name}
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="block space-y-1.5">
            <span className="text-[12px] font-medium text-[var(--fg-secondary)]">
              Issue Title
            </span>
            <Input
              aria-label="Issue Title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Fix stale cache invalidation on empty key"
              maxLength={300}
              disabled={submitting}
            />
          </label>
        </div>

        <label className="block space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[var(--fg-secondary)]">
              Issue Description
            </span>
            <span className="font-mono text-[11px] text-[var(--fg-muted)]">
              {description.length}/12000
            </span>
          </div>
          <textarea
            aria-label="Issue Description"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe the observed behavior, expected behavior, and reproduction details..."
            rows={4}
            maxLength={12000}
            disabled={submitting}
            className="w-full rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--bg-canvas)] px-3 py-2 text-[13px] text-[var(--fg-primary)] placeholder:text-[var(--fg-muted)] focus:border-[var(--accent)] focus:outline-none disabled:opacity-50"
          />
        </label>

        <div className="grid gap-4 md:grid-cols-2">
          <label className="block space-y-1.5">
            <span className="text-[12px] font-medium text-[var(--fg-secondary)]">
              Labels (optional, comma-separated)
            </span>
            <Input
              aria-label="Labels"
              value={labelsInput}
              onChange={(e) => setLabelsInput(e.target.value)}
              placeholder="bug, cache"
              disabled={submitting}
            />
          </label>

          <label className="block space-y-1.5">
            <span className="text-[12px] font-medium text-[var(--fg-secondary)]">
              GitHub Issue URL (optional)
            </span>
            <Input
              aria-label="GitHub Issue URL"
              value={issueUrl}
              onChange={(e) => setIssueUrl(e.target.value)}
              placeholder="https://github.com/owner/repo/issues/123"
              maxLength={500}
              disabled={submitting}
            />
          </label>
        </div>

        {formError ? (
          <p role="alert" className="text-[12px] text-[var(--status-error-fg)]">
            {formError}
          </p>
        ) : null}

        <div className="flex items-center justify-between gap-4 pt-1">
          <p className="text-[12px] text-[var(--fg-muted)]">
            External generation requires <code className="font-mono">ALLOW_EXTERNAL_CODE_GENERATION=true</code> on the local backend.
          </p>
          <Button type="submit" disabled={submitting || readyRepos.length === 0}>
            {submitting ? "Starting Run..." : "Generate Candidate Patch"}
          </Button>
        </div>
      </form>

      {loading ? (
        <LoadingState label="Loading patch-generation runs..." />
      ) : loadError ? (
        <ErrorState title="Could not load runs" message={loadError} />
      ) : runs.length === 0 ? (
        <EmptyState
          icon={<Activity className="h-5 w-5" aria-hidden="true" />}
          title="No patch runs recorded"
          description="Submit an issue against a ready repository above to generate and inspect a grounded candidate diff."
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-[340px_1fr]">
          <section aria-label="Recent patch runs" className="space-y-2">
            <h2 className="text-[12px] font-medium uppercase tracking-wider text-[var(--fg-muted)]">
              Recent Runs ({runs.length})
            </h2>
            <div className="divide-y divide-[var(--border-subtle)] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              {runs.map((run) => {
                const badge = runStatusBadge(run);
                const selected = run.run_id === selectedRunId;
                return (
                  <button
                    key={run.run_id}
                    type="button"
                    onClick={() => setSelectedRunId(run.run_id)}
                    aria-current={selected ? "true" : undefined}
                    className={`w-full cursor-pointer px-3.5 py-3 text-left transition-colors ${
                      selected
                        ? "bg-[var(--bg-elevated)]"
                        : "hover:bg-[var(--bg-elevated)]/50"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="line-clamp-1 text-[13px] font-medium text-[var(--fg-primary)]">
                        {run.issue_title}
                      </span>
                      <StatusBadge label={badge.label} tone={badge.tone} />
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--fg-muted)]">
                      <span className="truncate">
                        {repoNameById.get(run.repository_id) ?? run.repository_id.slice(0, 8)}
                      </span>
                      <span className="shrink-0">{formatTimestamp(run.created_at)}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>

          <section aria-label="Run inspection" className="min-w-0 space-y-4">
            {detailLoading && !selectedDetail ? (
              <LoadingState label="Loading run details..." />
            ) : detailError ? (
              <ErrorState title="Could not load run details" message={detailError} />
            ) : !selectedDetail ? (
              <EmptyState
                icon={<Activity className="h-5 w-5" aria-hidden="true" />}
                title="Select a run"
                description="Choose a run from the list to inspect analysis, retrieved evidence, plan, and unified diff."
              />
            ) : (
              <div className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-[15px] font-semibold text-[var(--fg-primary)]">
                      {selectedDetail.issue_title}
                    </h2>
                    <p className="mt-0.5 font-mono text-[11px] text-[var(--fg-muted)]">
                      Commit {selectedDetail.commit_sha.slice(0, 12)} · Attempts: {selectedDetail.attempts}
                    </p>
                  </div>
                  <StatusBadge
                    label={runStatusBadge(selectedDetail).label}
                    tone={runStatusBadge(selectedDetail).tone}
                  />
                </div>

                <div className="flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-[12px] text-[var(--fg-secondary)]">
                  <ShieldAlert className="h-4 w-4 shrink-0 text-[var(--status-warning-fg)]" aria-hidden="true" />
                  <span>
                    Read-only candidate preview. Patches are never auto-applied, committed, or published without explicit M5 human approval.
                  </span>
                </div>

                {selectedDetail.error_message || selectedDetail.failure_reason ? (
                  <div
                    role="alert"
                    className="rounded-[var(--radius-sm)] border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-[var(--status-error-fg)]"
                  >
                    {selectedDetail.error_code ? (
                      <span className="mr-1.5 font-mono font-semibold">[{selectedDetail.error_code}]</span>
                    ) : null}
                    {selectedDetail.error_message ?? selectedDetail.failure_reason}
                  </div>
                ) : null}

                <Tabs
                  items={DETAIL_TABS}
                  value={activeTab}
                  onChange={setActiveTab}
                  ariaLabel="Run detail sections"
                />

                {activeTab === "diff" ? (
                  <div className="space-y-3">
                    {selectedDetail.validation ? (
                      <div className="flex flex-wrap items-center gap-2 text-[12px]">
                        <StatusBadge
                          label={selectedDetail.validation.valid ? "Validation Passed" : "Validation Failed"}
                          tone={selectedDetail.validation.valid ? "success" : "error"}
                        />
                        {selectedDetail.validation.changed_paths.map((path) => (
                          <code
                            key={path}
                            className="rounded bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--fg-secondary)]"
                          >
                            {path}
                          </code>
                        ))}
                      </div>
                    ) : null}

                    {selectedDetail.validation && selectedDetail.validation.errors.length > 0 ? (
                      <ul className="list-disc space-y-1 pl-5 text-[12px] text-[var(--status-error-fg)]">
                        {selectedDetail.validation.errors.map((err) => (
                          <li key={err}>{err}</li>
                        ))}
                      </ul>
                    ) : null}

                    {selectedDetail.validation?.diagnostics && selectedDetail.validation.diagnostics.length > 0 ? (
                      <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2">
                        <p className="mb-1 text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                          Diagnostics
                        </p>
                        <ul className="list-disc space-y-1 pl-4 text-[12px] text-[var(--fg-secondary)]">
                          {selectedDetail.validation.diagnostics.map((diag, idx) => (
                            <li key={`${idx}-${diag}`}>{diag}</li>
                          ))}
                        </ul>
                      </div>
                    ) : null}

                    {selectedDetail.patch ? (
                      <div className="space-y-2">
                        {selectedDetail.patch.rationale ? (
                          <p className="text-[12px] text-[var(--fg-secondary)]">
                            {selectedDetail.patch.rationale}
                          </p>
                        ) : null}
                        <div className="overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2">
                          {renderUnifiedDiff(selectedDetail.patch.unified_diff)}
                        </div>
                      </div>
                    ) : (
                      <p className="text-[13px] text-[var(--fg-muted)]">
                        No candidate unified diff has been generated for this run yet.
                      </p>
                    )}
                  </div>
                ) : null}

                {activeTab === "plan" ? (
                  <div className="space-y-4">
                    {selectedDetail.plan ? (
                      <div className="space-y-2">
                        <h3 className="text-[13px] font-medium text-[var(--fg-primary)]">
                          Proposed Fix Plan
                        </h3>
                        <p className="text-[12px] text-[var(--fg-secondary)]">
                          {selectedDetail.plan.proposed_change}
                        </p>
                        <ul className="space-y-2">
                          {selectedDetail.plan.changes.map((change, idx) => (
                            <li
                              key={`${change.path}-${change.symbol_name}-${idx}`}
                              className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-[12px]"
                            >
                              <div className="flex flex-wrap items-center gap-2">
                                <StatusBadge
                                  label={change.change_type === "create_test" ? "New Test" : "Modify"}
                                  tone={change.change_type === "create_test" ? "info" : "neutral"}
                                />
                                <code className="font-mono text-[var(--fg-primary)]">{change.path}</code>
                                <span className="font-mono text-[var(--fg-muted)]">#{change.symbol_name}</span>
                              </div>
                              <p className="mt-1 text-[var(--fg-secondary)]">{change.reason}</p>
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : (
                      <p className="text-[13px] text-[var(--fg-muted)]">No fix plan available.</p>
                    )}

                    {selectedDetail.evidence.length > 0 ? (
                      <div className="space-y-2">
                        <h3 className="text-[13px] font-medium text-[var(--fg-primary)]">
                          Retrieved Evidence ({selectedDetail.evidence.length})
                        </h3>
                        <ul className="space-y-1.5">
                          {selectedDetail.evidence.map((ev, idx) => (
                            <li
                              key={`${ev.path}-${ev.symbol_name}-${idx}`}
                              className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 text-[12px]"
                            >
                              <span className="font-mono text-[var(--fg-primary)]">
                                {ev.path} · {ev.symbol_name} (L{ev.line_start}-{ev.line_end})
                              </span>
                              <span className="font-mono text-[11px] text-[var(--fg-muted)]">
                                rank #{ev.rank} · score {ev.score.toFixed(3)}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}
                  </div>
                ) : null}

                {activeTab === "analysis" ? (
                  selectedDetail.issue_analysis ? (
                    <div className="space-y-3 text-[12px]">
                      <div className="flex flex-wrap items-center gap-2">
                        <StatusBadge label={selectedDetail.issue_analysis.outcome} tone="info" />
                        <span className="rounded bg-[var(--bg-canvas)] px-2 py-0.5 font-mono text-[var(--fg-secondary)]">
                          {selectedDetail.issue_analysis.category}
                        </span>
                      </div>
                      <p className="text-[13px] text-[var(--fg-primary)]">
                        {selectedDetail.issue_analysis.summary}
                      </p>
                      {selectedDetail.issue_analysis.observed_behavior ? (
                        <div>
                          <span className="font-medium text-[var(--fg-secondary)]">Observed: </span>
                          <span className="text-[var(--fg-primary)]">
                            {selectedDetail.issue_analysis.observed_behavior}
                          </span>
                        </div>
                      ) : null}
                      {selectedDetail.issue_analysis.expected_behavior ? (
                        <div>
                          <span className="font-medium text-[var(--fg-secondary)]">Expected: </span>
                          <span className="text-[var(--fg-primary)]">
                            {selectedDetail.issue_analysis.expected_behavior}
                          </span>
                        </div>
                      ) : null}
                      {selectedDetail.issue_analysis.acceptance_criteria.length > 0 ? (
                        <div>
                          <div className="font-medium text-[var(--fg-secondary)]">Acceptance Criteria</div>
                          <ul className="mt-1 list-disc space-y-1 pl-5 text-[var(--fg-primary)]">
                            {selectedDetail.issue_analysis.acceptance_criteria.map((c) => (
                              <li key={c}>{c}</li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                    </div>
                  ) : (
                    <p className="text-[13px] text-[var(--fg-muted)]">No issue analysis available.</p>
                  )
                ) : null}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
