export interface NavItem {
  id: "overview" | "repositories" | "runs" | "reviews" | "analytics";
  label: string;
  href: string;
  description: string;
}

export const NAV_ITEMS: readonly NavItem[] = [
  {
    id: "overview",
    label: "Overview",
    href: "/",
    description: "System readiness, active workspace boundaries, and pipeline status.",
  },
  {
    id: "repositories",
    label: "Repositories",
    href: "/repositories",
    description: "Public GitHub repository ingestion, AST parsing, and hybrid RAG indexing.",
  },
  {
    id: "runs",
    label: "Agent Runs",
    href: "/runs",
    description: "Issue-to-patch LangGraph execution, Docker validation, and reflection logs.",
  },
  {
    id: "reviews",
    label: "Reviews",
    href: "/reviews",
    description: "Human-in-the-loop patch inspection, approval decisions, and PR publication.",
  },
  {
    id: "analytics",
    label: "Analytics",
    href: "/analytics",
    description: "Retrieval evaluation benchmarks, latency metrics, and run outcomes.",
  },
] as const;
