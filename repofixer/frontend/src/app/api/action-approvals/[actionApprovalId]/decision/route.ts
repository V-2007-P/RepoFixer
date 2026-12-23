import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ actionApprovalId: string }> };

export async function POST(request: NextRequest, context: RouteContext) {
  const { actionApprovalId } = await context.params;
  if (!isValidUuid(actionApprovalId)) {
    return NextResponse.json(
      { code: "invalid_id", message: "Invalid action_approval_id." },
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
      { code: "invalid_payload", message: "Decision payload must be a JSON object." },
      { status: 422 },
    );
  }

  const input = rawBody as Record<string, unknown>;
  if (
    input.decision !== "approved" &&
    input.decision !== "rejected" &&
    input.decision !== "revoked"
  ) {
    return NextResponse.json(
      { code: "invalid_decision", message: "Decision must be 'approved', 'rejected', or 'revoked'." },
      { status: 422 },
    );
  }

  const reason = typeof input.reason === "string" ? input.reason.trim() : "";
  if (reason.length > 1000) {
    return NextResponse.json(
      { code: "invalid_reason", message: "Reason must not exceed 1000 characters." },
      { status: 422 },
    );
  }

  return proxyToBackend(`/api/v1/action-approvals/${actionApprovalId}/decision`, {
    method: "POST",
    body: JSON.stringify({
      decision: input.decision,
      reason,
    }),
  });
}
