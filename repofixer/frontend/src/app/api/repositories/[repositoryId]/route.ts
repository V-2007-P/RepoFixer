import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ repositoryId: string }> };

export async function GET(_request: NextRequest, context: RouteContext) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json({ code: "invalid_id", message: "Invalid repository ID." }, { status: 422 });
  }
  return proxyToBackend(`/api/v1/repositories/${repositoryId}`, { method: "GET" });
}

export async function DELETE(_request: NextRequest, context: RouteContext) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json({ code: "invalid_id", message: "Invalid repository ID." }, { status: 422 });
  }
  return proxyToBackend(`/api/v1/repositories/${repositoryId}`, { method: "DELETE" });
}
