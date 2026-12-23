import { NextRequest, NextResponse } from "next/server";
import { isValidUuid, proxyToBackend } from "@/lib/backend-proxy";

type RouteContext = { params: Promise<{ runId: string }> };

const SHA256_RE = /^[0-9a-f]{64}$/i;

function isValidCommitSelector(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const trimmed = value.trim();
  return (
    trimmed.length >= 7 &&
    trimmed.length <= 64 &&
    !trimmed.startsWith("-") &&
    !/\s/.test(trimmed)
  );
}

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
      { code: "invalid_payload", message: "Publication payload must be a JSON object." },
      { status: 422 },
    );
  }

  const input = rawBody as Record<string, unknown>;
  if (typeof input.expected_approval_id !== "string" || !isValidUuid(input.expected_approval_id.trim())) {
    return NextResponse.json(
      { code: "invalid_approval_id", message: "expected_approval_id must be a valid UUID." },
      { status: 422 },
    );
  }
  if (
    typeof input.expected_patch_sha256 !== "string" ||
    !SHA256_RE.test(input.expected_patch_sha256.trim())
  ) {
    return NextResponse.json(
      { code: "invalid_patch_sha256", message: "expected_patch_sha256 must be a 64-character SHA-256 hex digest." },
      { status: 422 },
    );
  }
  if (!isValidCommitSelector(input.expected_base_commit_sha)) {
    return NextResponse.json(
      { code: "invalid_base_commit_sha", message: "expected_base_commit_sha must be a valid commit SHA." },
      { status: 422 },
    );
  }

  // Forward only exact PublishRunRequest fields; never forward actor or credentials.
  const sanitizedPayload = {
    expected_approval_id: input.expected_approval_id.trim(),
    expected_patch_sha256: input.expected_patch_sha256.trim(),
    expected_base_commit_sha: input.expected_base_commit_sha.trim(),
  };

  return proxyToBackend(`/api/v1/runs/${runId}/publish`, {
    method: "POST",
    body: JSON.stringify(sanitizedPayload),
  });
}
