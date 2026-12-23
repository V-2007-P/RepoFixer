import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ repositoryId: string }> };

export async function POST(request: NextRequest, context: RouteContext) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json({ code: "invalid_id", message: "Invalid repository ID." }, { status: 422 });
  }
  const body = await request.text();
  return proxyToBackend(`/api/v1/repositories/${repositoryId}/index`, {
    method: "POST",
    body: body || undefined,
  });
}
