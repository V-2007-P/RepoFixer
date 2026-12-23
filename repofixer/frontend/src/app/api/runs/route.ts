import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

export async function GET(request: NextRequest) {
  const params = new URLSearchParams();
  const repositoryId = request.nextUrl.searchParams.get("repository_id");
  if (repositoryId !== null && repositoryId !== "") {
    if (!isValidUuid(repositoryId)) {
      return NextResponse.json(
        { code: "invalid_id", message: "Invalid repository ID." },
        { status: 422 },
      );
    }
    params.set("repository_id", repositoryId);
  }

  const limitRaw = request.nextUrl.searchParams.get("limit");
  if (limitRaw !== null && limitRaw !== "") {
    const parsed = Number(limitRaw);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 200) {
      return NextResponse.json(
        { code: "invalid_limit", message: "limit must be an integer between 1 and 200." },
        { status: 422 },
      );
    }
    params.set("limit", String(parsed));
  }

  const query = params.toString();
  const suffix = query ? `?${query}` : "";
  return proxyToBackend(`/api/v1/runs${suffix}`, { method: "GET" });
}
