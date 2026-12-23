import { BarChart3 } from "lucide-react";
import { WorkspacePlaceholder } from "@/components/workspace-page";

export default function AnalyticsPage() {
  return (
    <WorkspacePlaceholder
      title="Analytics"
      description="Retrieval quality benchmarks, evaluation metrics, and execution outcome summaries."
      badgeLabel="No Runs"
      badgeTone="neutral"
      icon={<BarChart3 className="h-4 w-4" aria-hidden="true" />}
      emptyTitle="No evaluation metrics yet"
      emptyDescription="Retrieval Recall@5, Precision@5, MRR, nDCG@5, and execution latency summaries will appear here after evaluation runs complete."
    />
  );
}
