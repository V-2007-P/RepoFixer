import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ repositoryId: string }> },
) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json(
      { code: "invalid_repository_id", message: "Repository ID must be a valid UUID." },
      { status: 400 },
    );
  }
  return proxyToBackend(`/api/v1/repositories/${repositoryId}/preflight`, { method: "GET" });
}

export async function POST(
  req: NextRequest,
  context: { params: Promise<{ repositoryId: string }> },
) {
  const { repositoryId } = await context.params;
  if (!isValidUuid(repositoryId)) {
    return NextResponse.json(
      { code: "invalid_repository_id", message: "Repository ID must be a valid UUID." },
      { status: 400 },
    );
  }
  const body = await req.text();
  return proxyToBackend(`/api/v1/repositories/${repositoryId}/preflight`, {
    method: "POST",
    body: body || "{}",
  });
}
