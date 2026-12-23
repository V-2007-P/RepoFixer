"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Play, RefreshCw, ShieldAlert, Wrench } from "lucide-react";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/ui/status-badge";
import {
  getRepositoryPreflight,
  runRepositoryPreflight,
  type RepositoryPreflightProfile,
} from "@/lib/preflight-client";
import {
  decideActionApproval,
  listActionApprovals,
  type ActionApprovalRequest,
} from "@/lib/reviews-client";

interface PreflightPanelProps {
  repositoryId: string;
  disabled?: boolean;
}

export function PreflightPanel({ repositoryId, disabled }: PreflightPanelProps) {
  const [profile, setProfile] = useState<RepositoryPreflightProfile | null>(null);
  const [pendingActions, setPendingActions] = useState<ActionApprovalRequest[]>([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedRoot, setSelectedRoot] = useState<string>("");
  const [selectedPy, setSelectedPy] = useState<string>("");
  const [selectedCmd, setSelectedCmd] = useState<string>("");

  const load = useCallback(async () => {
    try {
      const [prof, actions] = await Promise.all([
        getRepositoryPreflight(repositoryId),
        listActionApprovals({ repositoryId, status: "pending" }).catch(() => []),
      ]);
      setProfile(prof);
      setPendingActions(actions);
      if (prof) {
        setSelectedRoot(prof.project_root);
        setSelectedPy(prof.selected_python_version);
        setSelectedCmd(prof.selected_test_command_id ?? "");
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load preflight.");
    } finally {
      setLoading(false);
    }
  }, [repositoryId]);

  useEffect(() => {
    void load();
  }, [load]);

  async function handleRun(overrides: Parameters<typeof runRepositoryPreflight>[1] = {}) {
    setError(null);
    setRunning(true);
    try {
      const next = await runRepositoryPreflight(repositoryId, overrides);
      setProfile(next);
      const actions = await listActionApprovals({ repositoryId, status: "pending" }).catch(() => []);
      setPendingActions(actions);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Preflight failed.");
    } finally {
      setRunning(false);
    }
  }

  async function handleApproveAction(actionId: string, decision: "approved" | "rejected") {
    setError(null);
    setRunning(true);
    try {
      await decideActionApproval(actionId, {
        decision,
        reason: decision === "approved" ? "Approved during repository preflight" : "Rejected in preflight",
      });
      if (decision === "approved") {
        await handleRun();
      } else {
        await load();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit approval decision.");
      setRunning(false);
    }
  }

  const badge = !profile
    ? { label: "Not Verified", tone: "neutral" as const }
    : profile.status === "ready"
      ? { label: "Preflight Ready", tone: "success" as const }
      : profile.status === "baseline_failed"
        ? { label: "Baseline Failed", tone: "warning" as const }
        : profile.status === "needs_user_input"
          ? { label: "Needs Input", tone: "warning" as const }
          : profile.status === "provisioning"
            ? pendingActions.length > 0 || profile.pending_action_approval_ids.length > 0
              ? { label: "HITL Pending", tone: "info" as const }
              : { label: "Provisioning", tone: "info" as const }
            : profile.status === "failed"
              ? { label: "Preflight Failed", tone: "error" as const }
              : { label: "Pending", tone: "neutral" as const };

  return (
    <div className="mt-3 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-[12px]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Wrench className="h-3.5 w-3.5 text-[var(--fg-muted)]" aria-hidden="true" />
          <span className="font-medium text-[var(--fg-primary)]">Repository Preflight</span>
          <StatusBadge label={badge.label} tone={badge.tone} />
          {profile?.env_cache_key ? (
            <span className="font-mono text-[11px] text-emerald-400">
              Env Cached ({profile.env_cache_key.slice(0, 8)})
            </span>
          ) : null}
        </div>
        <Button
          variant="secondary"
          size="sm"
          disabled={disabled || running || loading}
          onClick={() => void handleRun()}
        >
          {running ? (
            <RefreshCw className="mr-1.5 h-3 w-3 animate-spin" aria-hidden="true" />
          ) : (
            <Play className="mr-1.5 h-3 w-3" aria-hidden="true" />
          )}
          {running ? "Running Preflight..." : profile ? "Re-run Preflight" : "Run Preflight"}
        </Button>
      </div>

      {profile ? (
        <div className="mt-2 grid gap-2 text-[11px] text-[var(--fg-secondary)] sm:grid-cols-3">
          <div>
            <span className="text-[var(--fg-muted)]">Runtime / Root: </span>
            <span className="font-mono">
              Python {profile.selected_python_version} · {profile.project_root}
            </span>
          </div>
          <div>
            <span className="text-[var(--fg-muted)]">Test Command: </span>
            <span className="font-mono">{profile.selected_test_command_id ?? "None"}</span>
          </div>
          <div>
            <span className="text-[var(--fg-muted)]">Baseline: </span>
            <span className="font-mono">
              {profile.baseline_status}
              {profile.baseline_failing_tests.length > 0
                ? ` (${profile.baseline_failing_tests.length} failing${profile.baseline_acknowledged ? ", acknowledged" : ""})`
                : ""}
            </span>
          </div>
        </div>
      ) : null}

      {profile?.status === "needs_user_input" ? (
        <div className="mt-2 space-y-2 border-t border-[var(--border-subtle)] pt-2">
          <div className="flex flex-wrap items-end gap-2">
            {profile.candidate_project_roots.length > 1 ? (
              <label className="flex flex-col gap-1 text-[11px]">
                <span>Project Root</span>
                <select
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 font-mono"
                  value={selectedRoot}
                  onChange={(e) => setSelectedRoot(e.target.value)}
                >
                  {profile.candidate_project_roots.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            {profile.candidate_python_versions.length > 0 ? (
              <label className="flex flex-col gap-1 text-[11px]">
                <span>Python Version</span>
                <select
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 font-mono"
                  value={selectedPy}
                  onChange={(e) => setSelectedPy(e.target.value)}
                >
                  {Array.from(new Set([...profile.candidate_python_versions, "3.12"])).map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            {profile.candidate_test_commands.length > 1 ? (
              <label className="flex flex-col gap-1 text-[11px]">
                <span>Test Command</span>
                <select
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 font-mono"
                  value={selectedCmd}
                  onChange={(e) => setSelectedCmd(e.target.value)}
                >
                  {profile.candidate_test_commands.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            <Button
              variant="primary"
              size="sm"
              disabled={running}
              onClick={() =>
                void handleRun({
                  selected_project_root: selectedRoot || undefined,
                  selected_python_version: selectedPy || undefined,
                  selected_test_command_id: selectedCmd || undefined,
                })
              }
            >
              Confirm & Resume
            </Button>
          </div>
        </div>
      ) : null}

      {profile?.status === "baseline_failed" ? (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded border border-amber-500/30 bg-amber-500/10 p-2 text-amber-300">
          <div className="space-y-0.5">
            <div className="font-medium">
              {profile.baseline_failing_tests.length || 1} pre-existing baseline test(s) failed on base commit.
            </div>
            {profile.baseline_failing_tests.length > 0 ? (
              <div className="font-mono text-[11px]">
                {profile.baseline_failing_tests.slice(0, 5).join(", ")}
              </div>
            ) : null}
          </div>
          <Button
            variant="primary"
            size="sm"
            disabled={running}
            onClick={() => void handleRun({ acknowledge_baseline_failures: true })}
          >
            <CheckCircle2 className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
            Acknowledge & Mark Ready
          </Button>
        </div>
      ) : null}

      {pendingActions.length > 0 ? (
        <div className="mt-2 space-y-2 border-t border-[var(--border-subtle)] pt-2">
          {pendingActions.map((act) => (
            <div
              key={act.action_approval_id}
              className="space-y-2 rounded border border-sky-500/30 bg-sky-500/10 p-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-mono font-medium text-[var(--fg-primary)]">{act.action_type}</span>
                  <span className="ml-2 text-[var(--fg-secondary)]">{act.requested_action}</span>
                  {act.purpose ? (
                    <div className="mt-0.5 text-[11px] text-[var(--fg-muted)]">{act.purpose}</div>
                  ) : null}
                </div>
                <div className="flex gap-1.5">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={running}
                    onClick={() => void handleApproveAction(act.action_approval_id, "rejected")}
                  >
                    Reject
                  </Button>
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={running}
                    onClick={() => void handleApproveAction(act.action_approval_id, "approved")}
                  >
                    Approve & Resume
                  </Button>
                </div>
              </div>
              {act.network_targets.length > 0 ? (
                <div className="font-mono text-[11px] text-[var(--fg-secondary)]">
                  Targets: {act.network_targets.join(", ")}
                </div>
              ) : null}
              {act.dependencies.length > 0 ? (
                <div className="space-y-1 rounded border border-sky-500/20 bg-[var(--bg-surface)]/70 p-2 text-[11px]">
                  {act.dependencies.slice(0, 8).map((dep, idx) => (
                    <div key={`${dep.normalized_name}-${idx}`} className="flex flex-wrap items-center justify-between gap-2 font-mono">
                      <span className="text-[var(--fg-primary)]">
                        {dep.normalized_name}=={dep.resolved_version || dep.version_spec || "unpinned"}
                      </span>
                      <span className="text-[var(--fg-muted)]">
                        {dep.wheel_sha256 ? `sha256:${dep.wheel_sha256.slice(0, 12)}` : "no-hash"}
                        {dep.provenance_status ? ` · prov:${dep.provenance_status}` : ""}
                      </span>
                    </div>
                  ))}
                  {act.dependencies.length > 8 ? (
                    <div className="text-[11px] text-[var(--fg-muted)]">
                      +{act.dependencies.length - 8} more package(s)
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          ))}
        </div>
      ) : null}

      {error || profile?.error_message ? (
        <div className="mt-2 flex items-start gap-1.5 text-[11px] text-rose-400">
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{error ?? profile?.error_message}</span>
        </div>
      ) : null}
    </div>
  );
}
