import * as React from "react";
import { cn } from "@/lib/cn";

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  hint?: string;
  error?: string;
  mono?: boolean;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, label, hint, error, mono = false, id, ...props }, ref) => {
    const generatedId = React.useId();
    const inputId = id ?? generatedId;
    return (
      <div className="flex flex-col gap-1.5">
        {label ? (
          <label
            htmlFor={inputId}
            className="text-xs font-medium text-[var(--fg-secondary)]"
          >
            {label}
          </label>
        ) : null}
        <input
          ref={ref}
          id={inputId}
          aria-invalid={Boolean(error)}
          className={cn(
            "h-8 w-full rounded-[var(--radius-md)] border bg-[var(--bg-surface)] px-2.5 text-[13px] text-[var(--fg-primary)] placeholder:text-[var(--fg-muted)] transition-colors",
            error
              ? "border-[var(--status-error)]"
              : "border-[var(--border-subtle)] hover:border-[var(--border-strong)] focus:border-[var(--accent)]",
            mono && "font-mono text-xs",
            className,
          )}
          {...props}
        />
        {error ? (
          <p className="text-xs text-[var(--status-error)]" role="alert">
            {error}
          </p>
        ) : hint ? (
          <p className="text-xs text-[var(--fg-muted)]">{hint}</p>
        ) : null}
      </div>
    );
  },
);
Input.displayName = "Input";
