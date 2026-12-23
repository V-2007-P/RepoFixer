import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ runId: string }> };

export async function POST(request: NextRequest, context: RouteContext) {
  const { runId } = await context.params;
  if (!isValidUuid(runId)) {
    return NextResponse.json(
      { code: "invalid_id", message: "Invalid run ID." },
      { status: 422 },
    );
  }

  let rawBody: unknown;
  try {
    rawBody = await request.json();
  } catch {
    return NextResponse.json(
      { code: "invalid_json", message: "Request body must be valid JSON." },
      { status: 400 },
    );
  }

  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return NextResponse.json(
      { code: "invalid_payload", message: "Approval payload must be a JSON object." },
      { status: 422 },
    );
  }

  const input = rawBody as Record<string, unknown>;
  if (input.decision !== "approved" && input.decision !== "rejected") {
    return NextResponse.json(
      { code: "invalid_decision", message: "Decision must be 'approved' or 'rejected'." },
      { status: 422 },
    );
  }

  const comment = typeof input.comment === "string" ? input.comment.trim() : "";
  if (comment.length > 2000) {
    return NextResponse.json(
      { code: "invalid_comment", message: "Comment must not exceed 2000 characters." },
      { status: 422 },
    );
  }

  // Forward only exact ApproveRunRequest fields; actor is always derived server-side.
  const sanitizedPayload: Record<string, unknown> = {
    decision: input.decision,
    comment,
  };
  if (typeof input.base_branch === "string" && input.base_branch.trim()) {
    sanitizedPayload.base_branch = input.base_branch.trim();
  }
  if (typeof input.expected_patch_sha256 === "string" && input.expected_patch_sha256.trim()) {
    sanitizedPayload.expected_patch_sha256 = input.expected_patch_sha256.trim();
  }
  if (typeof input.expected_base_commit_sha === "string" && input.expected_base_commit_sha.trim()) {
    sanitizedPayload.expected_base_commit_sha = input.expected_base_commit_sha.trim();
  }

  return proxyToBackend(`/api/v1/runs/${runId}/approval`, {
    method: "POST",
    body: JSON.stringify(sanitizedPayload),
  });
}
