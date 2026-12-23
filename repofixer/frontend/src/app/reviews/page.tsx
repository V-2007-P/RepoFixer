"use client";

import * as React from "react";
import { CheckCircle2, ExternalLink, GitPullRequest, Play, RefreshCw, ShieldAlert, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState, ErrorState, LoadingState } from "@/components/ui/state-views";
import { StatusBadge, type StatusTone } from "@/components/ui/status-badge";
import { listRepositories, type RepositorySummary } from "@/lib/repositories-client";
import {
  decideActionApproval,
  executePatchRun,
  formatApprovalError,
  formatPublicationError,
  getApprovalEligibility,
  getPublicationEligibility,
  getRunExecution,
  getRunReview,
  isEligibleForReview,
  listActionApprovals,
  publishPatchRun,
  submitRunApproval,
  type ActionApprovalRequest,
  type ApprovalDecision,
  type FormattedApprovalError,
  type FormattedPublicationError,
  type RunApprovalResponse,
  type RunExecutionResponse,
  type RunPublicationResponse,
  type RunReviewResponse,
} from "@/lib/reviews-client";
import {
  getPatchRun,
  listPatchRuns,
  RunApiError,
  type PatchRunDetailResponse,
  type PatchRunSummary,
} from "@/lib/runs-client";

const MAX_EXECUTION_POLL_CYCLES = 60;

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

function executionStatusBadge(execution: RunExecutionResponse | null): {
  label: string;
  tone: StatusTone;
} {
  if (!execution) {
    return { label: "Not Run", tone: "neutral" };
  }
  if (execution.status === "running") {
    return { label: "Running", tone: "info" };
  }
  if (execution.status === "succeeded") {
    return { label: "Passed", tone: "success" };
  }
  if (execution.execution_status === "timeout") {
    return { label: "Timed Out", tone: "error" };
  }
  if (execution.patch_application_status === "rejected") {
    return { label: "Patch Rejected", tone: "error" };
  }
  if (execution.execution_status === "docker_unavailable") {
    return { label: "Docker Unavailable", tone: "warning" };
  }
  return { label: "Failed", tone: "error" };
}

function approvalStatusBadge(approval: RunApprovalResponse | null): {
  label: string;
  tone: StatusTone;
} {
  if (!approval) {
    return { label: "Not Decided", tone: "neutral" };
  }
  if (approval.status === "approved" || approval.status === "completed") {
    return { label: "Approved", tone: "success" };
  }
  if (approval.status === "rejected") {
    return { label: "Rejected", tone: "error" };
  }
  if (approval.status === "changes_requested") {
    return { label: "Changes Requested", tone: "warning" };
  }
  if (approval.status === "stale") {
    return { label: "Stale", tone: "warning" };
  }
  if (approval.status === "expired") {
    return { label: "Expired", tone: "warning" };
  }
  return { label: "Pending", tone: "info" };
}

function publicationStatusBadge(
  publication: RunPublicationResponse | null,
  approval: RunApprovalResponse | null,
  eligible: boolean,
  publishing: boolean,
): { label: string; tone: StatusTone } {
  if (publishing) {
    return { label: "Publishing…", tone: "info" };
  }
  if (publication) {
    if (publication.status === "completed" || publication.status === "published") {
      return { label: "Published", tone: "success" };
    }
    if (publication.status === "in_progress") {
      return { label: "In Progress", tone: "info" };
    }
    if (publication.status === "blocked") {
      return { label: "Blocked", tone: "warning" };
    }
    if (publication.status === "failed") {
      return { label: "Failed", tone: "error" };
    }
    if (publication.status === "stale") {
      return { label: "Stale Approval", tone: "warning" };
    }
  }
  if (approval?.status === "stale") {
    return { label: "Stale Approval", tone: "warning" };
  }
  if (eligible) {
    return { label: "Ready to Publish", tone: "info" };
  }
  return { label: "Not Eligible", tone: "neutral" };
}

function ineligibleReasonLabel(run: PatchRunSummary): string {
  if (run.status === "queued") return "Queued";
  if (run.status === "running") return "Generating";
  if (run.status === "failed") return run.error_code ?? "Failed";
  return run.workflow_status ?? "Not Eligible";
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

export default function ReviewsPage() {
  const [repos, setRepos] = React.useState<RepositorySummary[]>([]);
  const [runs, setRuns] = React.useState<PatchRunSummary[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [loadError, setLoadError] = React.useState<string | null>(null);

  const [selectedRunId, setSelectedRunId] = React.useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = React.useState<PatchRunDetailResponse | null>(null);
  const [selectedReview, setSelectedReview] = React.useState<RunReviewResponse | null>(null);
  const [detailLoading, setDetailLoading] = React.useState(false);
  const [detailError, setDetailError] = React.useState<string | null>(null);

  const [executing, setExecuting] = React.useState(false);
  const [executeError, setExecuteError] = React.useState<string | null>(null);
  const [pendingActionApprovals, setPendingActionApprovals] = React.useState<ActionApprovalRequest[]>([]);
  const [actionSubmittingId, setActionSubmittingId] = React.useState<string | null>(null);
  const [actionDecisionError, setActionDecisionError] = React.useState<string | null>(null);

  const [confirmDecision, setConfirmDecision] = React.useState<ApprovalDecision | null>(null);
  const [approvalComment, setApprovalComment] = React.useState("");
  const [approvalSubmitting, setApprovalSubmitting] = React.useState(false);
  const [approvalError, setApprovalError] = React.useState<FormattedApprovalError | null>(null);
  const [approvalSuccess, setApprovalSuccess] = React.useState<string | null>(null);

  const [confirmPublishOpen, setConfirmPublishOpen] = React.useState(false);
  const [publishing, setPublishing] = React.useState(false);
  const [publishError, setPublishError] = React.useState<FormattedPublicationError | null>(null);
  const [publishSuccess, setPublishSuccess] = React.useState<string | null>(null);

  const pollCountRef = React.useRef(0);
  const selectedRunIdRef = React.useRef<string | null>(selectedRunId);
  selectedRunIdRef.current = selectedRunId;

  const repoNameById = React.useMemo(() => {
    const map = new Map<string, string>();
    for (const repo of repos) {
      map.set(repo.repository_id, repo.full_name);
    }
    return map;
  }, [repos]);

  const eligibleRuns = React.useMemo(() => runs.filter(isEligibleForReview), [runs]);
  const ineligibleRuns = React.useMemo(() => runs.filter((r) => !isEligibleForReview(r)), [runs]);

  const refreshQueue = React.useCallback(async () => {
    try {
      const [repoItems, runItems] = await Promise.all([listRepositories(), listPatchRuns()]);
      setRepos(repoItems);
      setRuns(runItems);
      setLoadError(null);
      const nextEligible = runItems.filter(isEligibleForReview);
      setSelectedRunId((prev) => {
        if (prev && nextEligible.some((r) => r.run_id === prev)) {
          return prev;
        }
        return nextEligible[0]?.run_id ?? null;
      });
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to load review queue.");
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void refreshQueue();
  }, [refreshQueue]);

  const refreshPendingActions = React.useCallback(
    async (repositoryId: string | null | undefined, signal?: AbortSignal) => {
      if (!repositoryId) {
        setPendingActionApprovals([]);
        return;
      }
      try {
        const items = await listActionApprovals(
          { repositoryId, status: "pending" },
          signal,
        );
        if (!signal?.aborted) {
          setPendingActionApprovals(items);
        }
      } catch {
        // Keep current state on transient lookup errors
      }
    },
    [],
  );

  const loadSelectedReview = React.useCallback(async (runId: string, signal?: AbortSignal) => {
    setDetailLoading(true);
    setDetailError(null);
    setExecuteError(null);
    setActionDecisionError(null);
    setPendingActionApprovals([]);
    setApprovalError(null);
    setApprovalSuccess(null);
    setConfirmDecision(null);
    setApprovalComment("");
    setConfirmPublishOpen(false);
    setPublishError(null);
    setPublishSuccess(null);
    try {
      const [detail, review] = await Promise.all([
        getPatchRun(runId, signal),
        getRunReview(runId, signal),
      ]);
      if (signal?.aborted || selectedRunIdRef.current !== runId) return;
      setSelectedDetail(detail);
      setSelectedReview(review);
      void refreshPendingActions(review.repository_id, signal);
    } catch (err) {
      if (signal?.aborted || (err instanceof Error && err.name === "AbortError")) return;
      setSelectedDetail(null);
      setSelectedReview(null);
      setDetailError(err instanceof Error ? err.message : "Failed to load patch review details.");
    } finally {
      if (!signal?.aborted) {
        setDetailLoading(false);
      }
    }
  }, []);

  React.useEffect(() => {
    if (!selectedRunId) {
      setSelectedDetail(null);
      setSelectedReview(null);
      return;
    }
    const controller = new AbortController();
    void loadSelectedReview(selectedRunId, controller.signal);
    return () => controller.abort();
  }, [selectedRunId, loadSelectedReview]);

  // Bounded polling while M4 execution is in 'running' state
  const executionStatus = selectedReview?.execution?.status ?? null;
  React.useEffect(() => {
    if (!selectedRunId || executionStatus !== "running") {
      pollCountRef.current = 0;
      return;
    }

    const controller = new AbortController();
    const timer = window.setInterval(async () => {
      if (pollCountRef.current >= MAX_EXECUTION_POLL_CYCLES) {
        window.clearInterval(timer);
        return;
      }
      pollCountRef.current += 1;
      try {
        const latest = await getRunExecution(selectedRunId, controller.signal);
        if (controller.signal.aborted || selectedRunIdRef.current !== selectedRunId || !latest) return;
        setSelectedReview((prev) =>
          prev && prev.run_id === selectedRunId ? { ...prev, execution: latest } : prev,
        );
        if (latest.status !== "running") {
          window.clearInterval(timer);
        }
      } catch {
        // Ignore transient poll errors; next tick or manual refresh will reconcile
      }
    }, 2000);

    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [selectedRunId, executionStatus]);

  async function handleRunTests() {
    if (!selectedRunId || executing) return;
    setExecuting(true);
    setExecuteError(null);
    const targetRunId = selectedRunId;
    try {
      const execRecord = await executePatchRun(targetRunId);
      if (selectedRunIdRef.current === targetRunId) {
        setSelectedReview((prev) =>
          prev && prev.run_id === targetRunId ? { ...prev, execution: execRecord } : prev,
        );
        void refreshPendingActions(execRecord.repository_id);
      }
    } catch (err) {
      const msg =
        err instanceof RunApiError
          ? `${err.code}: ${err.message}`
          : err instanceof Error
            ? err.message
            : "Test execution request failed.";
      setExecuteError(msg);
      // Reconcile persisted execution state on conflict or error
      try {
        const latest = await getRunExecution(targetRunId);
        if (selectedRunIdRef.current === targetRunId && latest) {
          setSelectedReview((prev) =>
            prev && prev.run_id === targetRunId ? { ...prev, execution: latest } : prev,
          );
        }
      } catch {
        // Keep surfaced error message
      }
    } finally {
      setExecuting(false);
    }
  }

  async function handleActionDecision(
    actionApprovalId: string,
    decision: "approved" | "rejected",
  ) {
    if (!selectedReview || actionSubmittingId) return;
    setActionSubmittingId(actionApprovalId);
    setActionDecisionError(null);
    try {
      await decideActionApproval(actionApprovalId, {
        decision,
        reason:
          decision === "approved"
            ? "Explicit human approval in RepoFixer Reviews UI"
            : "Rejected in RepoFixer Reviews UI",
      });
      await refreshPendingActions(selectedReview.repository_id);
      if (decision === "approved") {
        await handleRunTests();
      }
    } catch (err) {
      setActionDecisionError(
        err instanceof Error ? err.message : "Failed to submit HITL action decision.",
      );
    } finally {
      setActionSubmittingId(null);
    }
  }

  async function handleConfirmApproval() {
    if (
      !selectedRunId ||
      !confirmDecision ||
      approvalSubmitting ||
      !selectedReview?.patch_sha256
    ) {
      return;
    }
    const targetRunId = selectedRunId;
    const chosenDecision = confirmDecision;
    const expectedPatchSha256 = selectedReview.patch_sha256;
    const expectedBaseCommitSha = selectedReview.commit_sha;

    setApprovalSubmitting(true);
    setApprovalError(null);
    setApprovalSuccess(null);
    try {
      const saved = await submitRunApproval(targetRunId, {
        decision: chosenDecision,
        comment: approvalComment.trim(),
        expected_patch_sha256: expectedPatchSha256,
        expected_base_commit_sha: expectedBaseCommitSha,
      });
      if (selectedRunIdRef.current !== targetRunId) return;
      setConfirmDecision(null);
      setApprovalComment("");
      setApprovalSuccess(
        `Patch ${saved.decision ?? chosenDecision} recorded for ${saved.patch_sha256.slice(0, 12)}.`,
      );
      const refreshedReview = await getRunReview(targetRunId);
      if (selectedRunIdRef.current === targetRunId) {
        setSelectedReview(refreshedReview);
      }
    } catch (err) {
      const formatted = formatApprovalError(err);
      setConfirmDecision(null);
      setApprovalError(formatted);
      if (err instanceof RunApiError && err.code === "duplicate_approval") {
        try {
          const refreshedReview = await getRunReview(targetRunId);
          if (selectedRunIdRef.current === targetRunId) {
            setSelectedReview(refreshedReview);
          }
        } catch {
          // Keep surfaced conflict error message
        }
      }
    } finally {
      setApprovalSubmitting(false);
    }
  }

  async function handleConfirmPublish() {
    if (
      !selectedRunId ||
      publishing ||
      !selectedReview?.patch_sha256 ||
      !selectedReview.approval?.approval_id
    ) {
      return;
    }
    const targetRunId = selectedRunId;
    const expectedApprovalId = selectedReview.approval.approval_id;
    const expectedPatchSha256 = selectedReview.patch_sha256;
    const expectedBaseCommitSha = selectedReview.commit_sha;

    setPublishing(true);
    setPublishError(null);
    setPublishSuccess(null);
    try {
      const result = await publishPatchRun(targetRunId, {
        expected_approval_id: expectedApprovalId,
        expected_patch_sha256: expectedPatchSha256,
        expected_base_commit_sha: expectedBaseCommitSha,
      });
      if (selectedRunIdRef.current !== targetRunId) return;
      setConfirmPublishOpen(false);
      if (result.status === "published" || result.status === "completed") {
        setPublishSuccess(
          result.pull_request_number
            ? `Pull request #${result.pull_request_number} published${result.branch_name ? ` on branch ${result.branch_name}` : ""}.`
            : "GitHub pull request published.",
        );
      } else {
        setPublishError({
          message: result.failure_reason
            ? `GitHub publication did not complete (${result.status}): ${result.failure_reason}`
            : `GitHub publication did not complete (status: ${result.status}).`,
          requiresRefresh: true,
        });
      }
      const refreshedReview = await getRunReview(targetRunId);
      if (selectedRunIdRef.current === targetRunId) {
        setSelectedReview(refreshedReview);
      }
    } catch (err) {
      const formatted = formatPublicationError(err);
      setConfirmPublishOpen(false);
      setPublishError(formatted);
      try {
        const refreshedReview = await getRunReview(targetRunId);
        if (selectedRunIdRef.current === targetRunId) {
          setSelectedReview(refreshedReview);
        }
      } catch {
        // Keep surfaced publication error message
      }
    } finally {
      setPublishing(false);
    }
  }

  const execution = selectedReview?.execution ?? null;
  const execBadge = executionStatusBadge(execution);
  const approval = selectedReview?.approval ?? null;
  const approvalBadge = approvalStatusBadge(approval);
  const approvalEligibility = getApprovalEligibility(selectedDetail, selectedReview);
  const approvalActionsDisabled =
    !approvalEligibility.eligible || approvalSubmitting || detailLoading;
  const publication = selectedReview?.publication ?? null;
  const publicationEligibility = getPublicationEligibility(selectedDetail, selectedReview);
  const publicationBadge = publicationStatusBadge(
    publication,
    approval,
    publicationEligibility.eligible,
    publishing,
  );
  const createPrDisabled =
    !publicationEligibility.eligible || publishing || detailLoading || approvalSubmitting;
  const runTestsDisabled =
    !selectedRunId ||
    executing ||
    detailLoading ||
    execution?.status === "running" ||
    execution?.status === "succeeded";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--border-subtle)] pb-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <GitPullRequest className="h-4 w-4 text-[var(--fg-muted)]" aria-hidden="true" />
            <h1 className="text-[18px] font-semibold tracking-tight text-[var(--fg-primary)]">
              Reviews
            </h1>
            <StatusBadge label="Stage 3 · Review & Publish" tone="info" />
          </div>
          <p className="text-[13px] text-[var(--fg-secondary)]">
            Inspect eligible patches, run isolated M4 tests, record human approval, and publish approved pull requests to GitHub.
          </p>
        </div>

        <Button
          variant="secondary"
          size="sm"
          onClick={() => {
            void refreshQueue();
            if (selectedRunId) {
              void loadSelectedReview(selectedRunId);
            }
          }}
          disabled={loading}
        >
          <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          Refresh
        </Button>
      </div>

      {loading ? (
        <LoadingState label="Loading review queue…" />
      ) : loadError ? (
        <ErrorState
          title="Unable to load review queue"
          message={loadError}
          action={
            <Button variant="secondary" size="sm" onClick={() => void refreshQueue()}>
              Retry
            </Button>
          }
        />
      ) : eligibleRuns.length === 0 ? (
        <div className="space-y-4">
          <EmptyState
            title="No eligible patches ready for review"
            description="Only completed patch runs with a passing validation result appear in the review queue."
          />
          {ineligibleRuns.length > 0 ? (
            <div className="rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
              <h2 className="mb-2 text-[12px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                Ineligible Runs ({ineligibleRuns.length})
              </h2>
              <ul className="divide-y divide-[var(--border-subtle)]">
                {ineligibleRuns.slice(0, 6).map((run) => (
                  <li key={run.run_id} className="flex items-center justify-between gap-3 py-2 text-[12px]">
                    <div className="min-w-0">
                      <p className="truncate font-medium text-[var(--fg-secondary)]">{run.issue_title}</p>
                      <p className="truncate font-mono text-[11px] text-[var(--fg-muted)]">
                        {repoNameById.get(run.repository_id) ?? run.repository_id} · {run.run_id.slice(0, 8)}
                      </p>
                    </div>
                    <StatusBadge label={ineligibleReasonLabel(run)} tone="neutral" />
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
          {/* Left column: Eligible review queue */}
          <aside className="space-y-4">
            <section className="rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              <div className="border-b border-[var(--border-subtle)] px-3.5 py-2.5">
                <h2 className="text-[12px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                  Eligible Runs ({eligibleRuns.length})
                </h2>
              </div>
              <ul className="divide-y divide-[var(--border-subtle)]" role="listbox" aria-label="Eligible patch runs">
                {eligibleRuns.map((run) => {
                  const selected = run.run_id === selectedRunId;
                  return (
                    <li key={run.run_id}>
                      <button
                        type="button"
                        role="option"
                        aria-selected={selected}
                        onClick={() => setSelectedRunId(run.run_id)}
                        className={`w-full px-3.5 py-3 text-left transition-colors ${
                          selected
                            ? "bg-[var(--bg-subtle)]"
                            : "hover:bg-[var(--bg-canvas)]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="line-clamp-2 text-[13px] font-medium text-[var(--fg-primary)]">
                            {run.issue_title}
                          </span>
                          <StatusBadge label="Ready" tone="success" />
                        </div>
                        <p className="mt-1 truncate text-[12px] text-[var(--fg-secondary)]">
                          {repoNameById.get(run.repository_id) ?? run.repository_id}
                        </p>
                        <p className="mt-1 font-mono text-[11px] text-[var(--fg-muted)]">
                          {run.run_id.slice(0, 8)} · {run.commit_sha.slice(0, 7)} · {formatTimestamp(run.created_at)}
                        </p>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </section>

            {ineligibleRuns.length > 0 ? (
              <section className="rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                <div className="border-b border-[var(--border-subtle)] px-3.5 py-2">
                  <h2 className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                    Not Reviewable ({ineligibleRuns.length})
                  </h2>
                </div>
                <ul className="divide-y divide-[var(--border-subtle)]">
                  {ineligibleRuns.slice(0, 5).map((run) => (
                    <li key={run.run_id} className="flex items-center justify-between gap-2 px-3.5 py-2 text-[12px] opacity-75">
                      <div className="min-w-0">
                        <p className="truncate text-[var(--fg-secondary)]">{run.issue_title}</p>
                        <p className="font-mono text-[11px] text-[var(--fg-muted)]">{run.run_id.slice(0, 8)}</p>
                      </div>
                      <StatusBadge label={ineligibleReasonLabel(run)} tone="neutral" />
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}
          </aside>

          {/* Right column: Selected patch review + M4 execution */}
          <main className="min-w-0 space-y-5">
            {detailLoading && !selectedDetail ? (
              <LoadingState label="Loading patch review details…" />
            ) : detailError ? (
              <ErrorState
                title="Failed to load review details"
                message={detailError}
                action={
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => selectedRunId && void loadSelectedReview(selectedRunId)}
                  >
                    Retry
                  </Button>
                }
              />
            ) : selectedDetail && selectedReview ? (
              <>
                {/* Patch Review Panel */}
                <section className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                  <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
                    <div className="min-w-0 space-y-1">
                      <h2 className="text-[15px] font-semibold text-[var(--fg-primary)]">
                        {selectedDetail.issue_title}
                      </h2>
                      <p className="text-[12px] text-[var(--fg-secondary)]">
                        {repoNameById.get(selectedDetail.repository_id) ?? selectedDetail.repository_id}
                      </p>
                    </div>
                    <StatusBadge
                      label={selectedDetail.validation?.valid ? "Patch Validated" : "Validation Required"}
                      tone={selectedDetail.validation?.valid ? "success" : "warning"}
                    />
                  </div>

                  <dl className="grid gap-3 text-[12px] sm:grid-cols-3">
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">Run ID</dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedDetail.run_id}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">Base Commit</dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedDetail.commit_sha}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">Patch SHA-256</dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedReview.patch_sha256 ?? "Unavailable"}
                      </dd>
                    </div>
                  </dl>

                  {selectedDetail.issue_analysis?.summary ? (
                    <div className="space-y-1">
                      <p className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                        Issue Summary
                      </p>
                      <p className="text-[13px] leading-relaxed text-[var(--fg-secondary)]">
                        {selectedDetail.issue_analysis.summary}
                      </p>
                    </div>
                  ) : null}

                  {selectedDetail.validation?.changed_paths && selectedDetail.validation.changed_paths.length > 0 ? (
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                        Changed Files:
                      </span>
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

                  {selectedDetail.patch ? (
                    <div className="space-y-2">
                      {selectedDetail.patch.rationale ? (
                        <p className="text-[12px] text-[var(--fg-secondary)]">
                          {selectedDetail.patch.rationale}
                        </p>
                      ) : null}
                      <div className="max-h-[420px] overflow-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2">
                        {renderUnifiedDiff(selectedDetail.patch.unified_diff)}
                      </div>
                    </div>
                  ) : (
                    <p className="text-[13px] text-[var(--fg-muted)]">
                      No unified diff is available for this run.
                    </p>
                  )}
                </section>

                {/* M4 Execution Panel */}
                <section className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2">
                        <h3 className="text-[14px] font-semibold text-[var(--fg-primary)]">
                          Isolated Test Execution (M4)
                        </h3>
                        <StatusBadge label={execBadge.label} tone={execBadge.tone} />
                      </div>
                      <p className="text-[12px] text-[var(--fg-secondary)]">
                        Runs the project test suite inside a hardened, network-disabled Docker container.
                      </p>
                    </div>

                    <Button
                      variant="primary"
                      size="sm"
                      onClick={() => void handleRunTests()}
                      disabled={runTestsDisabled}
                    >
                      <Play className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                      {executing || execution?.status === "running"
                        ? "Running Tests…"
                        : execution?.status === "succeeded"
                          ? "Tests Passed"
                          : "Run Tests"}
                    </Button>
                  </div>

                  {executeError ? (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-[var(--radius-sm)] border border-[var(--status-error)]/30 bg-[var(--status-error-bg)] px-3 py-2 text-[12px] text-[var(--status-error)]"
                    >
                      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>{executeError}</span>
                    </div>
                  ) : null}

                  {execution ? (
                    <div className="space-y-3">
                      <dl className="grid gap-3 text-[12px] sm:grid-cols-3">
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Patch Application
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-primary)]">
                            {execution.patch_application_status ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Command ID
                          </dt>
                          <dd className="mt-0.5 font-mono text-[var(--fg-primary)]">
                            {execution.test_command_id ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Exit Code / Duration
                          </dt>
                          <dd className="mt-0.5 font-mono text-[var(--fg-primary)]">
                            {execution.test_exit_code ?? "—"} ·{" "}
                            {execution.duration_seconds !== null
                              ? `${execution.duration_seconds.toFixed(2)}s`
                              : "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Failure Category
                          </dt>
                          <dd className="mt-0.5 font-mono text-[var(--fg-secondary)]">
                            {execution.failure_category ?? "none"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Cleanup Status
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-secondary)]">
                            {execution.cleanup_status ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Updated
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-secondary)]">
                            {formatTimestamp(execution.updated_at)}
                          </dd>
                        </div>
                      </dl>

                      {execution.validation_strategy ? (
                        <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-muted)]/40 p-2.5 text-xs space-y-1">
                          <div className="flex flex-wrap items-center gap-3">
                            <span>
                              <span className="text-[var(--fg-muted)]">Strategy:</span>{" "}
                              <span className="font-mono text-[var(--fg-primary)]">
                                {execution.validation_strategy.strategy}
                              </span>
                            </span>
                            <span>
                              <span className="text-[var(--fg-muted)]">Framework:</span>{" "}
                              <span className="font-mono text-[var(--fg-primary)]">
                                {execution.selected_test_framework ?? execution.validation_strategy.preferred_test_runner}
                              </span>
                            </span>
                            <span>
                              <span className="text-[var(--fg-muted)]">Existing tests:</span>{" "}
                              <span className="text-[var(--fg-primary)]">
                                {execution.tests_already_existed ? "Yes" : "No"}
                              </span>
                            </span>
                            <span>
                              <span className="text-[var(--fg-muted)]">Generated tests:</span>{" "}
                              <span className="text-[var(--fg-primary)]">
                                {execution.generated_tests_created && execution.generated_test_paths?.length
                                  ? execution.generated_test_paths.join(", ")
                                  : "None"}
                              </span>
                            </span>
                          </div>
                          {execution.differential_check ? (
                            <p className="font-mono text-[11px] text-[var(--fg-secondary)]">
                              Base: {execution.differential_check.base_status} (
                              {execution.differential_check.expected_failure_classification}) → Patched:{" "}
                              {execution.differential_check.patched_status}
                            </p>
                          ) : null}
                        </div>
                      ) : null}

                      {execution.test_command.length > 0 ? (
                        <div className="space-y-1">
                          <p className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                            Selected Command
                          </p>
                          <code className="block overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--fg-secondary)]">
                            {execution.test_command.join(" ")}
                          </code>
                        </div>
                      ) : null}

                      {execution.error_message ? (
                        <p className="text-[12px] text-[var(--status-error)]">
                          {execution.error_code ? `${execution.error_code}: ` : ""}
                          {execution.error_message}
                        </p>
                      ) : null}

                      {pendingActionApprovals.length > 0 ? (
                        <div className="space-y-3 rounded-[var(--radius-sm)] border border-[var(--status-warning)]/40 bg-[var(--status-warning-bg)] p-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div>
                              <h4 className="text-[13px] font-semibold text-[var(--fg-primary)]">
                                HITL Action Approval Required
                              </h4>
                              <p className="text-[11px] text-[var(--fg-secondary)]">
                                M4 provisioning is paused until you explicitly approve or reject this scoped action.
                              </p>
                            </div>
                            <StatusBadge label="Pending HITL" tone="warning" />
                          </div>

                          {actionDecisionError ? (
                            <p className="text-[12px] text-[var(--status-error)]">{actionDecisionError}</p>
                          ) : null}

                          {pendingActionApprovals.map((req) => (
                            <div
                              key={req.action_approval_id}
                              className="space-y-2.5 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-[12px]"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="font-mono font-semibold text-[var(--fg-primary)]">
                                  {req.action_type}
                                </span>
                                <span className="font-mono text-[11px] text-[var(--fg-muted)]">
                                  ID: {req.action_approval_id}
                                </span>
                              </div>
                              <p className="text-[var(--fg-primary)]">{req.requested_action}</p>
                              <p className="text-[11px] text-[var(--fg-secondary)]">
                                Purpose: {req.purpose} · Binding:{" "}
                                <span className="font-mono">{req.binding_digest.slice(0, 16)}…</span>
                              </p>
                              {req.network_targets.length > 0 ? (
                                <p className="font-mono text-[11px] text-[var(--fg-secondary)]">
                                  Targets: {req.network_targets.join(", ")}
                                </p>
                              ) : null}
                              {req.dependencies.length > 0 ? (
                                <div className="max-h-48 overflow-auto rounded border border-[var(--border-subtle)]">
                                  <table className="w-full text-left text-[11px]">
                                    <thead className="bg-[var(--bg-muted)] text-[var(--fg-muted)]">
                                      <tr>
                                        <th className="px-2 py-1">Package</th>
                                        <th className="px-2 py-1">Version</th>
                                        <th className="px-2 py-1">Scope</th>
                                        <th className="px-2 py-1">Wheel / SHA-256</th>
                                        <th className="px-2 py-1">Provenance</th>
                                      </tr>
                                    </thead>
                                    <tbody className="divide-y divide-[var(--border-subtle)]">
                                      {req.dependencies.map((dep, idx) => (
                                        <tr key={`${dep.normalized_name}-${idx}`}>
                                          <td className="px-2 py-1 font-mono text-[var(--fg-primary)]">
                                            {dep.package_name}
                                          </td>
                                          <td className="px-2 py-1 font-mono text-[var(--fg-secondary)]">
                                            {dep.resolved_version || dep.version_spec || "—"}
                                          </td>
                                          <td className="px-2 py-1 text-[var(--fg-secondary)]">
                                            {dep.relationship ? `${dep.relationship}: ` : ""}
                                            {dep.parent_or_reason || dep.purpose}
                                          </td>
                                          <td className="px-2 py-1 font-mono text-[var(--fg-muted)]">
                                            {dep.wheel_filename || "—"}
                                            {dep.wheel_sha256
                                              ? ` (${dep.wheel_sha256.slice(0, 12)}…)`
                                              : ""}
                                          </td>
                                          <td className="px-2 py-1 font-mono text-[var(--fg-secondary)]">
                                            {dep.provenance_status || "—"}
                                          </td>
                                        </tr>
                                      ))}
                                    </tbody>
                                  </table>
                                </div>
                              ) : null}
                              <div className="flex flex-wrap items-center gap-2 pt-1">
                                <Button
                                  variant="primary"
                                  size="sm"
                                  disabled={actionSubmittingId !== null || executing}
                                  onClick={() =>
                                    void handleActionDecision(req.action_approval_id, "approved")
                                  }
                                >
                                  <CheckCircle2 className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                                  {actionSubmittingId === req.action_approval_id
                                    ? "Submitting…"
                                    : "Approve & Resume M4"}
                                </Button>
                                <Button
                                  variant="danger"
                                  size="sm"
                                  disabled={actionSubmittingId !== null || executing}
                                  onClick={() =>
                                    void handleActionDecision(req.action_approval_id, "rejected")
                                  }
                                >
                                  <XCircle className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                                  Reject
                                </Button>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : null}

                      {execution.stdout_excerpt ? (
                        <div className="space-y-1">
                          <p className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                            Stdout Excerpt
                          </p>
                          <pre className="max-h-48 overflow-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5 font-mono text-[11px] text-[var(--fg-secondary)]">
                            {execution.stdout_excerpt}
                          </pre>
                        </div>
                      ) : null}

                      {execution.stderr_excerpt ? (
                        <div className="space-y-1">
                          <p className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                            Stderr Excerpt
                          </p>
                          <pre className="max-h-48 overflow-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5 font-mono text-[11px] text-[var(--status-error)]">
                            {execution.stderr_excerpt}
                          </pre>
                        </div>
                      ) : null}
                    </div>
                  ) : (
                    <p className="text-[13px] text-[var(--fg-muted)]">
                      No isolated test execution has been run for this patch yet. Click &ldquo;Run Tests&rdquo; to verify it in Docker.
                    </p>
                  )}

                  <p className="border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--fg-muted)]">
                    M4 isolated verification is bound to the patch SHA-256 and base commit above.
                  </p>
                </section>

                {/* M5 Human Approval Panel */}
                <section className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2">
                        <h3 className="text-[14px] font-semibold text-[var(--fg-primary)]">
                          Human Approval (M5)
                        </h3>
                        <StatusBadge label={approvalBadge.label} tone={approvalBadge.tone} />
                      </div>
                      <p className="text-[12px] text-[var(--fg-secondary)]">
                        Explicit human sign-off bound to this exact candidate patch SHA-256 and pinned base commit.
                      </p>
                    </div>

                    <div className="flex items-center gap-2">
                      <Button
                        variant="danger"
                        size="sm"
                        onClick={() => {
                          setApprovalError(null);
                          setApprovalSuccess(null);
                          setApprovalComment("");
                          setConfirmDecision("rejected");
                        }}
                        disabled={approvalActionsDisabled}
                      >
                        <XCircle className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                        Reject
                      </Button>
                      <Button
                        variant="primary"
                        size="sm"
                        onClick={() => {
                          setApprovalError(null);
                          setApprovalSuccess(null);
                          setApprovalComment("");
                          setConfirmDecision("approved");
                        }}
                        disabled={approvalActionsDisabled}
                      >
                        <CheckCircle2 className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                        Approve
                      </Button>
                    </div>
                  </div>

                  <dl className="grid gap-3 text-[12px] sm:grid-cols-3">
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Target Patch SHA-256
                      </dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedReview.patch_sha256 ?? "Unavailable"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Target Base Commit
                      </dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedReview.commit_sha}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        M4 Execution Summary
                      </dt>
                      <dd className="mt-0.5 text-[var(--fg-secondary)]">
                        {execution
                          ? `${execBadge.label}${execution.test_command_id ? ` · ${execution.test_command_id}` : ""}${
                              execution.test_exit_code !== null ? ` (exit ${execution.test_exit_code})` : ""
                            }`
                          : "Not Run"}
                      </dd>
                    </div>
                  </dl>

                  {approvalSuccess ? (
                    <div
                      role="status"
                      className="rounded-[var(--radius-sm)] border border-[var(--status-success)]/30 bg-[var(--status-success-bg)] px-3 py-2 text-[12px] text-[var(--status-success)]"
                    >
                      {approvalSuccess}
                    </div>
                  ) : null}

                  {approvalError ? (
                    <div
                      role="alert"
                      className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--status-error)]/30 bg-[var(--status-error-bg)] px-3 py-2 text-[12px] text-[var(--status-error)]"
                    >
                      <div className="flex items-start gap-2">
                        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{approvalError.message}</span>
                      </div>
                      {approvalError.requiresRefresh && selectedRunId ? (
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => void loadSelectedReview(selectedRunId)}
                        >
                          Refresh Review
                        </Button>
                      ) : null}
                    </div>
                  ) : null}

                  {!approvalEligibility.eligible && approvalEligibility.reason ? (
                    <p className="text-[12px] text-[var(--fg-muted)]">{approvalEligibility.reason}</p>
                  ) : null}

                  {approval ? (
                    <div className="space-y-3 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3">
                      <dl className="grid gap-3 text-[12px] sm:grid-cols-4">
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Approval Status
                          </dt>
                          <dd className="mt-0.5 font-medium text-[var(--fg-primary)]">
                            {approval.status}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Decision
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-secondary)]">
                            {approval.decision ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Actor
                          </dt>
                          <dd className="mt-0.5 font-mono text-[var(--fg-secondary)]">
                            {approval.actor ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Decided At
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-secondary)]">
                            {approval.decided_at ? formatTimestamp(approval.decided_at) : "—"}
                          </dd>
                        </div>
                      </dl>
                      {approval.comment ? (
                        <div className="space-y-1">
                          <p className="text-[11px] font-medium uppercase tracking-wide text-[var(--fg-muted)]">
                            Decision Comment
                          </p>
                          <p className="text-[12px] text-[var(--fg-secondary)]">{approval.comment}</p>
                        </div>
                      ) : null}
                      {approval.stale_reason ? (
                        <p className="text-[12px] text-[var(--status-warning)]">
                          Stale reason: {approval.stale_reason}
                        </p>
                      ) : null}
                    </div>
                  ) : null}

                  <p className="border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--fg-muted)]">
                    Explicit human approval is bound to the exact patch SHA-256 and base commit above.
                  </p>
                </section>

                {/* M5 GitHub Publication Panel */}
                <section className="space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2">
                        <h3 className="text-[14px] font-semibold text-[var(--fg-primary)]">
                          GitHub Publication
                        </h3>
                        <StatusBadge label={publicationBadge.label} tone={publicationBadge.tone} />
                      </div>
                      <p className="text-[12px] text-[var(--fg-secondary)]">
                        Creates a feature branch and pull request on GitHub only after explicit human approval.
                      </p>
                    </div>

                    <Button
                      variant="primary"
                      size="sm"
                      onClick={() => {
                        setPublishError(null);
                        setPublishSuccess(null);
                        setConfirmPublishOpen(true);
                      }}
                      disabled={createPrDisabled}
                    >
                      <GitPullRequest className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                      {publishing
                        ? "Publishing…"
                        : publication?.status === "completed" || publication?.status === "published"
                          ? "Pull Request Published"
                          : "Create Pull Request"}
                    </Button>
                  </div>

                  <dl className="grid gap-3 text-[12px] sm:grid-cols-3">
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Repository / Issue
                      </dt>
                      <dd className="mt-0.5 truncate text-[var(--fg-secondary)]">
                        {repoNameById.get(selectedDetail.repository_id) ?? selectedDetail.repository_id} ·{" "}
                        {selectedDetail.issue_title}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Approval Status
                      </dt>
                      <dd className="mt-0.5 text-[var(--fg-secondary)]">
                        {approval ? approval.status : "Not Decided"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Target Base Branch
                      </dt>
                      <dd className="mt-0.5 font-mono text-[var(--fg-secondary)]">
                        {approval?.base_branch ?? publication?.base_branch ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Approval ID
                      </dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {approval?.approval_id ?? publication?.approval_id ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Patch SHA-256
                      </dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedReview.patch_sha256 ?? "Unavailable"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                        Base Commit SHA
                      </dt>
                      <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                        {selectedReview.commit_sha}
                      </dd>
                    </div>
                  </dl>

                  {publishSuccess ? (
                    <div
                      role="status"
                      className="rounded-[var(--radius-sm)] border border-[var(--status-success)]/30 bg-[var(--status-success-bg)] px-3 py-2 text-[12px] text-[var(--status-success)]"
                    >
                      {publishSuccess}
                    </div>
                  ) : null}

                  {publishError ? (
                    <div
                      role="alert"
                      className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--status-error)]/30 bg-[var(--status-error-bg)] px-3 py-2 text-[12px] text-[var(--status-error)]"
                    >
                      <div className="flex items-start gap-2">
                        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{publishError.message}</span>
                      </div>
                      {publishError.requiresRefresh && selectedRunId ? (
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => void loadSelectedReview(selectedRunId)}
                        >
                          Refresh Review
                        </Button>
                      ) : null}
                    </div>
                  ) : null}

                  {!publicationEligibility.eligible &&
                  publicationEligibility.reason &&
                  publication?.status !== "completed" &&
                  publication?.status !== "published" ? (
                    <p className="text-[12px] text-[var(--fg-muted)]">{publicationEligibility.reason}</p>
                  ) : null}

                  {publication ? (
                    <div className="space-y-3 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3">
                      <dl className="grid gap-3 text-[12px] sm:grid-cols-4">
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Publication Status
                          </dt>
                          <dd className="mt-0.5 font-medium text-[var(--fg-primary)]">
                            {publication.status}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Publication Branch
                          </dt>
                          <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                            {publication.branch_name ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Publication Commit
                          </dt>
                          <dd className="mt-0.5 truncate font-mono text-[var(--fg-secondary)]">
                            {publication.commit_sha ?? "—"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] uppercase tracking-wide text-[var(--fg-muted)]">
                            Pull Request
                          </dt>
                          <dd className="mt-0.5 text-[var(--fg-primary)]">
                            {publication.pull_request_url ? (
                              <a
                                href={publication.pull_request_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 font-medium text-[var(--accent)] hover:underline"
                              >
                                {publication.pull_request_number
                                  ? `#${publication.pull_request_number}`
                                  : "View Pull Request"}
                                <ExternalLink className="h-3 w-3" aria-hidden="true" />
                              </a>
                            ) : (
                              "—"
                            )}
                          </dd>
                        </div>
                      </dl>
                      {publication.failure_reason ? (
                        <p className="text-[12px] text-[var(--status-error)]">
                          Failure reason: {publication.failure_reason}
                        </p>
                      ) : null}
                    </div>
                  ) : null}
                </section>
              </>
            ) : null}
          </main>
        </div>
      )}

      {confirmDecision && selectedDetail && selectedReview ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="approval-dialog-title"
        >
          <div className="w-full max-w-lg space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-xl">
            <div className="space-y-1 border-b border-[var(--border-subtle)] pb-3">
              <h2 id="approval-dialog-title" className="text-[15px] font-semibold text-[var(--fg-primary)]">
                {confirmDecision === "approved" ? "Confirm Patch Approval" : "Confirm Patch Rejection"}
              </h2>
              <p className="text-[12px] text-[var(--fg-secondary)]">
                This decision is recorded against the exact patch SHA-256 and base commit below.
              </p>
            </div>

            <dl className="space-y-2 text-[12px]">
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Repository</dt>
                <dd className="truncate font-medium text-[var(--fg-primary)]">
                  {repoNameById.get(selectedDetail.repository_id) ?? selectedDetail.repository_id}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Issue</dt>
                <dd className="truncate text-[var(--fg-primary)]">{selectedDetail.issue_title}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Decision</dt>
                <dd className="font-semibold text-[var(--fg-primary)]">
                  {confirmDecision === "approved" ? "Approve" : "Reject"}
                </dd>
              </div>
              <div className="space-y-0.5">
                <dt className="text-[var(--fg-muted)]">Patch SHA-256</dt>
                <dd className="break-all font-mono text-[11px] text-[var(--fg-secondary)]">
                  {selectedReview.patch_sha256}
                </dd>
              </div>
              <div className="space-y-0.5">
                <dt className="text-[var(--fg-muted)]">Base Commit</dt>
                <dd className="break-all font-mono text-[11px] text-[var(--fg-secondary)]">
                  {selectedReview.commit_sha}
                </dd>
              </div>
            </dl>

            <div className="space-y-1.5">
              <label
                htmlFor="approval-comment"
                className="block text-[12px] font-medium text-[var(--fg-secondary)]"
              >
                {confirmDecision === "rejected" ? "Rejection reason (optional)" : "Comment (optional)"}
              </label>
              <textarea
                id="approval-comment"
                rows={3}
                maxLength={2000}
                value={approvalComment}
                onChange={(e) => setApprovalComment(e.target.value)}
                disabled={approvalSubmitting}
                placeholder={
                  confirmDecision === "rejected"
                    ? "Explain why this candidate patch is being rejected…"
                    : "Optional review note…"
                }
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-[12px] text-[var(--fg-primary)] placeholder:text-[var(--fg-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>

            <div className="flex justify-end gap-2 border-t border-[var(--border-subtle)] pt-3">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setConfirmDecision(null)}
                disabled={approvalSubmitting}
              >
                Cancel
              </Button>
              <Button
                variant={confirmDecision === "approved" ? "primary" : "danger"}
                size="sm"
                onClick={() => void handleConfirmApproval()}
                disabled={approvalSubmitting}
              >
                {approvalSubmitting
                  ? "Submitting…"
                  : confirmDecision === "approved"
                    ? "Confirm Approve"
                    : "Confirm Reject"}
              </Button>
            </div>
          </div>
        </div>
      ) : null}

      {confirmPublishOpen && selectedDetail && selectedReview && approval ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="publish-dialog-title"
        >
          <div className="w-full max-w-lg space-y-4 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-xl">
            <div className="space-y-1 border-b border-[var(--border-subtle)] pb-3">
              <h2 id="publish-dialog-title" className="text-[15px] font-semibold text-[var(--fg-primary)]">
                Confirm GitHub Pull Request Publication
              </h2>
              <p className="text-[12px] text-[var(--fg-secondary)]">
                This will push a new branch and open a pull request on GitHub for the approved patch below.
              </p>
            </div>

            <dl className="space-y-2 text-[12px]">
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Repository</dt>
                <dd className="truncate font-medium text-[var(--fg-primary)]">
                  {repoNameById.get(selectedDetail.repository_id) ?? selectedDetail.repository_id}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Issue</dt>
                <dd className="truncate text-[var(--fg-primary)]">{selectedDetail.issue_title}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[var(--fg-muted)]">Target Branch</dt>
                <dd className="font-mono font-medium text-[var(--fg-primary)]">{approval.base_branch}</dd>
              </div>
              <div className="space-y-0.5">
                <dt className="text-[var(--fg-muted)]">Approval ID</dt>
                <dd className="break-all font-mono text-[11px] text-[var(--fg-secondary)]">
                  {approval.approval_id}
                </dd>
              </div>
              <div className="space-y-0.5">
                <dt className="text-[var(--fg-muted)]">Patch SHA-256</dt>
                <dd className="break-all font-mono text-[11px] text-[var(--fg-secondary)]">
                  {selectedReview.patch_sha256}
                </dd>
              </div>
              <div className="space-y-0.5">
                <dt className="text-[var(--fg-muted)]">Base Commit SHA</dt>
                <dd className="break-all font-mono text-[11px] text-[var(--fg-secondary)]">
                  {selectedReview.commit_sha}
                </dd>
              </div>
            </dl>

            <div className="flex justify-end gap-2 border-t border-[var(--border-subtle)] pt-3">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setConfirmPublishOpen(false)}
                disabled={publishing}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={() => void handleConfirmPublish()}
                disabled={publishing}
              >
                {publishing ? "Creating Pull Request…" : "Confirm Create Pull Request"}
              </Button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
