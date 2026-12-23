import { Activity, FolderGit2, GitPullRequest, ShieldCheck } from "lucide-react";
import { StatusBadge } from "@/components/ui/status-badge";

const WORKSPACE_STAGES = [
  {
    id: "ingestion",
    title: "Repository Indexing",
    detail: "Acquire public GitHub repositories, parse Python AST symbols, and build hybrid search indexes.",
    status: "Standby",
    icon: <FolderGit2 className="h-4 w-4 text-[var(--fg-muted)]" aria-hidden="true" />,
  },
  {
    id: "orchestration",
    title: "Issue-to-Patch Planning",
    detail: "Retrieve grounded code evidence and generate bounded candidate diffs with reflection.",
    status: "Standby",
    icon: <Activity className="h-4 w-4 text-[var(--fg-muted)]" aria-hidden="true" />,
  },
  {
    id: "execution",
    title: "Isolated Test Verification",
    detail: "Apply candidate patches in ephemeral internal workspaces and run allowlisted tests in Docker.",
    status: "Sandboxed",
    icon: <ShieldCheck className="h-4 w-4 text-[var(--fg-muted)]" aria-hidden="true" />,
  },
  {
    id: "review",
    title: "Human Review & Pull Requests",
    detail: "Inspect verified diffs and explicitly approve before branching, pushing, or opening a PR.",
    status: "Approval Gated",
    icon: <GitPullRequest className="h-4 w-4 text-[var(--fg-muted)]" aria-hidden="true" />,
  },
] as const;

export default function OverviewPage() {
  return (
    <section aria-labelledby="workspace-heading" className="flex flex-col gap-8">
      <div className="flex flex-col gap-2 border-b border-[var(--border-subtle)] pb-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 id="workspace-heading" className="text-base font-semibold tracking-tight text-[var(--fg-primary)]">
            Workspace Overview
          </h2>
          <p className="mt-1 text-[13px] text-[var(--fg-secondary)]">
            Monitor repository readiness, issue-to-patch runs, and pending human approvals from one workspace.
          </p>
        </div>
        <StatusBadge label="Standby" tone="info" />
      </div>

      <div className="flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-medium uppercase tracking-wider text-[var(--fg-muted)]">
            Pipeline Stages
          </h3>
          <span className="text-xs text-[var(--fg-muted)]">No active session</span>
        </div>

        <div className="divide-y divide-[var(--border-subtle)] border-y border-[var(--border-subtle)]">
          {WORKSPACE_STAGES.map((stage) => (
            <div
              key={stage.id}
              className="flex flex-col gap-2 py-3.5 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="flex items-start gap-3">
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-[var(--radius-sm)] bg-[var(--bg-surface)]">
                  {stage.icon}
                </div>
                <div>
                  <p className="text-[13px] font-medium text-[var(--fg-primary)]">
                    {stage.title}
                  </p>
                  <p className="mt-0.5 text-xs text-[var(--fg-secondary)]">
                    {stage.detail}
                  </p>
                </div>
              </div>
              <div className="pl-10 sm:pl-0">
                <StatusBadge label={stage.status} tone="neutral" />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-1.5 pt-1">
        <p className="text-[13px] font-medium text-[var(--fg-primary)]">
          Ready for repository connection
        </p>
        <p className="max-w-xl text-[13px] leading-relaxed text-[var(--fg-secondary)]">
          No repositories or runs are active in this local session. Once connected to a running local service, indexed repositories, execution timelines, and patch reviews will populate across each workspace.
        </p>
      </div>
    </section>
  );
}
