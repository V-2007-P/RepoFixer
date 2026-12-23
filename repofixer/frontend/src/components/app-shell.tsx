"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  FolderGit2,
  GitPullRequest,
  LayoutGrid,
  Menu as MenuIcon,
  Moon,
  Sun,
  Terminal,
  X,
} from "lucide-react";
import { cn } from "@/lib/cn";
import { NAV_ITEMS, type NavItem } from "@/lib/navigation";
import { useTheme } from "@/components/theme-provider";
import { ensureCsrfToken } from "@/lib/auth-client";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/ui/status-badge";
import { Tooltip } from "@/components/ui/tooltip";

const NAV_ICONS: Record<NavItem["id"], React.ReactNode> = {
  overview: <LayoutGrid className="h-4 w-4" aria-hidden="true" />,
  repositories: <FolderGit2 className="h-4 w-4" aria-hidden="true" />,
  runs: <Activity className="h-4 w-4" aria-hidden="true" />,
  reviews: <GitPullRequest className="h-4 w-4" aria-hidden="true" />,
  analytics: <BarChart3 className="h-4 w-4" aria-hidden="true" />,
};

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = React.useState(false);

  React.useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  React.useEffect(() => {
    void ensureCsrfToken().catch(() => undefined);
  }, []);

  React.useEffect(() => {
    if (!mobileOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMobileOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileOpen]);

  const activeItem =
    NAV_ITEMS.find((item) =>
      item.href === "/" ? pathname === "/" : pathname.startsWith(item.href),
    ) ?? NAV_ITEMS[0];

  const renderNavLinks = () => (
    <nav aria-label="Primary navigation" className="flex flex-col gap-0.5 px-2.5">
      {NAV_ITEMS.map((item) => {
        const isActive =
          item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
        return (
          <Link
            key={item.id}
            href={item.href}
            aria-current={isActive ? "page" : undefined}
            className={cn(
              "flex items-center gap-2.5 rounded-[var(--radius-md)] px-2.5 py-1.5 text-[13px] font-medium transition-colors",
              isActive
                ? "bg-[var(--bg-surface-hover)] text-[var(--fg-primary)]"
                : "text-[var(--fg-secondary)] hover:bg-[var(--bg-surface-hover)]/60 hover:text-[var(--fg-primary)]",
            )}
          >
            <span className={isActive ? "text-[var(--accent)]" : "text-[var(--fg-muted)]"}>
              {NAV_ICONS[item.id]}
            </span>
            <span>{item.label}</span>
          </Link>
        );
      })}
    </nav>
  );

  return (
    <div className="flex min-h-screen bg-[var(--bg-canvas)] text-[var(--fg-primary)]">
      {/* Desktop persistent sidebar */}
      <aside className="hidden w-56 shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] md:flex">
        <div className="flex h-12 items-center justify-between border-b border-[var(--border-subtle)] px-4">
          <Link href="/" className="flex items-center gap-2 text-[13px] font-semibold tracking-tight">
            <span className="flex h-5 w-5 items-center justify-center rounded-[var(--radius-sm)] bg-[var(--accent)] text-[var(--accent-fg)]">
              <Terminal className="h-3 w-3" aria-hidden="true" />
            </span>
            <span>RepoFixer</span>
          </Link>
        </div>

        <div className="px-4 py-3">
          <div className="flex items-center justify-between rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-1.5">
            <span className="text-xs font-medium text-[var(--fg-secondary)]">Local Workspace</span>
            <StatusBadge label="Standby" tone="neutral" />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto py-1">{renderNavLinks()}</div>

        <div className="flex items-center justify-between border-t border-[var(--border-subtle)] px-4 py-2.5">
          <span className="text-[11px] text-[var(--fg-muted)]">Theme</span>
          <Tooltip content={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
            <Button
              variant="ghost"
              size="sm"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? (
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span className="capitalize">{theme}</span>
            </Button>
          </Tooltip>
        </div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-black/50"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]">
            <div className="flex h-12 items-center justify-between border-b border-[var(--border-subtle)] px-4">
              <span className="flex items-center gap-2 text-[13px] font-semibold">
                <Terminal className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
                RepoFixer
              </span>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setMobileOpen(false)}
                aria-label="Close navigation menu"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </Button>
            </div>
            <div className="flex-1 py-3">{renderNavLinks()}</div>
          </aside>
        </div>
      ) : null}

      {/* Main content area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 md:px-8">
          <div className="flex items-center gap-3">
            <Button
              variant="ghost"
              size="sm"
              className="md:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={mobileOpen}
            >
              <MenuIcon className="h-4 w-4" aria-hidden="true" />
            </Button>
            <h1 className="text-[13px] font-semibold text-[var(--fg-primary)]">
              {activeItem?.label ?? "Overview"}
            </h1>
          </div>
          <div className="flex items-center gap-2">
            <span className="hidden text-xs text-[var(--fg-muted)] sm:inline">
              Local environment
            </span>
            <Button
              variant="ghost"
              size="sm"
              className="md:hidden"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? (
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </Button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 md:px-8">
          {children}
        </main>
      </div>
    </div>
  );
}
