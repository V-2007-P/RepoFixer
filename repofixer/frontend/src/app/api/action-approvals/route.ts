import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

const ALLOWED_STATUSES = new Set([
  "pending",
  "approved",
  "rejected",
  "revoked",
  "expired",
  "consumed",
]);

export async function GET(request: NextRequest) {
  const { searchParams } = request.nextUrl;
  const repositoryId = searchParams.get("repository_id");
  const statusFilter = searchParams.get("status");
  const executionContextId = searchParams.get("execution_context_id");

  const params = new URLSearchParams();
  if (repositoryId) {
    if (!isValidUuid(repositoryId)) {
      return NextResponse.json(
        { code: "invalid_id", message: "Invalid repository_id." },
        { status: 422 },
      );
    }
    params.set("repository_id", repositoryId);
  }
  if (statusFilter) {
    if (!ALLOWED_STATUSES.has(statusFilter)) {
      return NextResponse.json(
        { code: "invalid_status", message: "Invalid status filter." },
        { status: 422 },
      );
    }
    params.set("status", statusFilter);
  }
  if (executionContextId && executionContextId.trim()) {
    params.set("execution_context_id", executionContextId.trim());
  }

  const query = params.toString();
  return proxyToBackend(`/api/v1/action-approvals${query ? `?${query}` : ""}`, {
    method: "GET",
  });
}
