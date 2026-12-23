import * as React from "react";
import { EmptyState } from "@/components/ui/state-views";
import { StatusBadge, type StatusTone } from "@/components/ui/status-badge";

export interface WorkspacePlaceholderProps {
  title: string;
  description: string;
  badgeLabel: string;
  badgeTone?: StatusTone;
  emptyTitle: string;
  emptyDescription: string;
  icon: React.ReactNode;
  children?: React.ReactNode;
}

export function WorkspacePlaceholder({
  title,
  description,
  badgeLabel,
  badgeTone = "neutral",
  emptyTitle,
  emptyDescription,
  icon,
  children,
}: WorkspacePlaceholderProps) {
  return (
    <section aria-labelledby="workspace-heading" className="flex flex-col gap-6">
      <div className="flex flex-col gap-2 border-b border-[var(--border-subtle)] pb-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 id="workspace-heading" className="text-base font-semibold tracking-tight text-[var(--fg-primary)]">
            {title}
          </h2>
          <p className="mt-1 text-[13px] text-[var(--fg-secondary)]">{description}</p>
        </div>
        <StatusBadge label={badgeLabel} tone={badgeTone} />
      </div>

      <EmptyState icon={icon} title={emptyTitle} description={emptyDescription} />

      {children}
    </section>
  );
}
