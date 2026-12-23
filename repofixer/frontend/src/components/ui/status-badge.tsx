import * as React from "react";
import { cn } from "@/lib/cn";

export type StatusTone = "neutral" | "success" | "warning" | "error" | "info";

const TONE_STYLES: Record<StatusTone, { badge: string; dot: string }> = {
  neutral: {
    badge: "bg-[var(--bg-subtle)] text-[var(--fg-secondary)] border-[var(--border-subtle)]",
    dot: "bg-[var(--fg-muted)]",
  },
  success: {
    badge: "bg-[var(--status-success-bg)] text-[var(--status-success)] border-transparent",
    dot: "bg-[var(--status-success)]",
  },
  warning: {
    badge: "bg-[var(--status-warning-bg)] text-[var(--status-warning)] border-transparent",
    dot: "bg-[var(--status-warning)]",
  },
  error: {
    badge: "bg-[var(--status-error-bg)] text-[var(--status-error)] border-transparent",
    dot: "bg-[var(--status-error)]",
  },
  info: {
    badge: "bg-[var(--status-info-bg)] text-[var(--status-info)] border-transparent",
    dot: "bg-[var(--status-info)]",
  },
};

export interface StatusBadgeProps {
  label: string;
  tone?: StatusTone;
  className?: string;
}

export function StatusBadge({ label, tone = "neutral", className }: StatusBadgeProps) {
  const styles = TONE_STYLES[tone];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2 py-0.5 text-[11px] font-medium tracking-tight",
        styles.badge,
        className,
      )}
    >
      <span aria-hidden="true" className={cn("h-1.5 w-1.5 rounded-full", styles.dot)} />
      {label}
    </span>
  );
}
