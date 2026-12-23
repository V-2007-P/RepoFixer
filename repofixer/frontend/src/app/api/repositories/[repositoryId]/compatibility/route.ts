import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ repositoryId: string }> };

export async function GET(request: NextRequest, context: RouteContext) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json(
      { code: "invalid_id", message: "Invalid repository ID." },
      { status: 422 },
    );
  }
  const refresh = request.nextUrl.searchParams.get("refresh") === "true";
  const suffix = refresh ? "?refresh=true" : "";
  return proxyToBackend(`/api/v1/repositories/${repositoryId}/compatibility${suffix}`, {
    method: "GET",
  });
}
