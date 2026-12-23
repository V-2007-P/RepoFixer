import type {
  GenerationUsageSummary,
  PatchRunDetailResponse,
  PatchRunSummary,
} from "./runs-client";

export interface PollSnapshotInput {
  targetRunId: string | null;
  getCurrentSelectedRunId: () => string | null;
  signal: AbortSignal;
  fetchRuns: () => Promise<PatchRunSummary[]>;
  fetchQuota: () => Promise<GenerationUsageSummary>;
  fetchDetail: (runId: string, signal?: AbortSignal) => Promise<PatchRunDetailResponse>;
}

export interface PollSnapshotResult {
  runs: PatchRunSummary[];
  quota: GenerationUsageSummary | null;
  detail: PatchRunDetailResponse | null;
  detailRunId: string | null;
}

/**
 * Fetch runs, quota, and the currently selected run detail in parallel before
 * committing state updates so terminal transitions cannot abort the detail fetch.
 */
export async function pollRunsSnapshot(
  input: PollSnapshotInput,
): Promise<PollSnapshotResult | null> {
  if (input.signal.aborted) return null;

  const fetchRuns = input.fetchRuns;
  const fetchQuota = input.fetchQuota;
  const fetchDetail = input.fetchDetail;

  const detailTarget =
    input.targetRunId && input.getCurrentSelectedRunId() === input.targetRunId
      ? input.targetRunId
      : null;

  const [runs, quota, detail] = await Promise.all([
    fetchRuns(),
    fetchQuota().catch(() => null),
    detailTarget ? fetchDetail(detailTarget, input.signal) : Promise.resolve(null),
  ]);

  if (input.signal.aborted) return null;

  const detailMatchesSelection =
    detail !== null &&
    detailTarget !== null &&
    input.getCurrentSelectedRunId() === detailTarget;

  return {
    runs,
    quota,
    detail: detailMatchesSelection ? detail : null,
    detailRunId: detailMatchesSelection ? detailTarget : null,
  };
}
