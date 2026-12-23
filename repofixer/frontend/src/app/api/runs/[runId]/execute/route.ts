import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ runId: string }> };

export async function POST(_request: NextRequest, context: RouteContext) {
  const { runId } = await context.params;
  if (!isValidUuid(runId)) {
    return NextResponse.json(
      { code: "invalid_id", message: "Invalid run ID." },
      { status: 422 },
    );
  }
  return proxyToBackend(`/api/v1/runs/${runId}/execute`, { method: "POST" });
}
