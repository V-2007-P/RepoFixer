import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { registerHooks } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith(".") && !path.extname(specifier)) {
      return nextResolve(`${specifier}.ts`, context);
    }
    return nextResolve(specifier, context);
  },
});

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

const PATCH_SHA = "c76f5ca490cac3a08035ef4a46ac652cd36897fe6777d133d34be7a1874e4e4b";
const COMMIT_SHA = "4183999d9b7e81af85dee070d5311299bdf5164c";

function makeDetail(overrides = {}) {
  return {
    run_id: "892628f7-3d5b-4ab3-b063-4c9a95ef1452",
    repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
    commit_sha: COMMIT_SHA,
    status: "completed",
    workflow_status: "success",
    issue_title: "Add tests for empty file handling",
    validation: { valid: true, changed_paths: ["tests/test_atomicwrites.py"] },
    ...overrides,
  };
}

function makeReview(overrides = {}) {
  return {
    run_id: "892628f7-3d5b-4ab3-b063-4c9a95ef1452",
    repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
    commit_sha: COMMIT_SHA,
    run_status: "completed",
    patch_sha256: PATCH_SHA,
    execution: {
      run_id: "892628f7-3d5b-4ab3-b063-4c9a95ef1452",
      repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
      commit_sha: COMMIT_SHA,
      patch_sha256: PATCH_SHA,
      status: "succeeded",
      patch_application_status: "applied",
      test_command_id: "pytest",
      test_command: ["python3", "-m", "pytest", "-q"],
      test_exit_code: 0,
      execution_status: "passed",
      duration_seconds: 0.43,
      failure_category: "none",
      error_code: null,
      error_message: null,
      cleanup_status: "cleaned",
      stdout_excerpt: "7 passed in 0.02s",
      stderr_excerpt: "",
      created_at: "2026-12-08T06:14:27Z",
      updated_at: "2026-12-08T06:14:30Z",
    },
    approval: null,
    publication: null,
    ...overrides,
  };
}

test("approval proxy route enforces UUID, validates decision, strips actor, and proxies to backend", () => {
  const routeSrc = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/runs/[runId]/approval/route.ts"),
    "utf8",
  );
  assert.match(routeSrc, /isValidUuid\(runId\)/);
  assert.match(routeSrc, /input\.decision !== "approved" && input\.decision !== "rejected"/);
  assert.match(routeSrc, /proxyToBackend\(`\/api\/v1\/runs\/\$\{runId\}\/approval`/);
  assert.equal(routeSrc.includes("input.actor"), false, "Proxy must never forward actor from browser");
});

test("Stage 2/3 reviews client and page never reference secrets or direct backend URL", () => {
  const clientSrc = fs.readFileSync(path.join(frontendRoot, "src/lib/reviews-client.ts"), "utf8");
  const pageSrc = fs.readFileSync(path.join(frontendRoot, "src/app/reviews/page.tsx"), "utf8");
  for (const src of [clientSrc, pageSrc]) {
    assert.equal(src.includes("REPOFIXER_API_TOKEN"), false);
    assert.equal(src.includes("127.0.0.1:8000"), false);
  }
});

test("reviews page includes confirmation dialog, Approve/Reject actions, and post-decision refresh", () => {
  const pageSrc = fs.readFileSync(path.join(frontendRoot, "src/app/reviews/page.tsx"), "utf8");
  assert.match(pageSrc, /Human Approval \(M5\)/);
  assert.match(pageSrc, /role="dialog"/);
  assert.match(pageSrc, /Confirm Approve/);
  assert.match(pageSrc, /Confirm Reject/);
  assert.match(pageSrc, /submitRunApproval/);
  assert.match(pageSrc, /getRunReview\(targetRunId\)/);
  assert.match(pageSrc, /Refresh Review/);
});

test("getApprovalEligibility enforces execution, hash/commit binding, and duplicate prevention", async () => {
  const { getApprovalEligibility } = await import("../src/lib/reviews-client.ts");

  assert.equal(getApprovalEligibility(makeDetail(), makeReview()).eligible, true);

  // Unavailable before successful execution
  const noExec = getApprovalEligibility(makeDetail(), makeReview({ execution: null }));
  assert.equal(noExec.eligible, false);
  assert.match(noExec.reason ?? "", /passing M4/i);

  const failedExec = getApprovalEligibility(
    makeDetail(),
    makeReview({ execution: { ...makeReview().execution, status: "failed" } }),
  );
  assert.equal(failedExec.eligible, false);

  // Stale patch hash or commit mismatch
  const stalePatch = getApprovalEligibility(
    makeDetail(),
    makeReview({ execution: { ...makeReview().execution, patch_sha256: "0".repeat(64) } }),
  );
  assert.equal(stalePatch.eligible, false);
  assert.match(stalePatch.reason ?? "", /patch SHA-256/i);

  const staleCommit = getApprovalEligibility(
    makeDetail(),
    makeReview({ execution: { ...makeReview().execution, commit_sha: "deadbeef1234" } }),
  );
  assert.equal(staleCommit.eligible, false);
  assert.match(staleCommit.reason ?? "", /base commit/i);

  // Duplicate/conflicting finalized decision prevention
  for (const status of ["approved", "rejected", "changes_requested", "completed"]) {
    const decided = getApprovalEligibility(
      makeDetail(),
      makeReview({ approval: { status, decision: status } }),
    );
    assert.equal(decided.eligible, false);
    assert.match(decided.reason ?? "", /finalized decision/i);
  }
});

test("submitRunApproval handles approve, reject, stale conflicts, duplicates, and API errors", async () => {
  const { submitRunApproval, formatApprovalError } = await import("../src/lib/reviews-client.ts");
  const { RunApiError } = await import("../src/lib/runs-client.ts");

  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url, init) => {
      assert.equal(url, "/api/runs/892628f7-3d5b-4ab3-b063-4c9a95ef1452/approval");
      assert.equal(init?.method, "POST");
      const body = JSON.parse(String(init?.body));
      assert.equal("actor" in body, false);

      if (body.expected_patch_sha256 === "1".repeat(64)) {
        return new Response(
          JSON.stringify({ detail: { code: "patch_hash_mismatch", message: "Patch hash mismatch" } }),
          { status: 409, headers: { "Content-Type": "application/json" } },
        );
      }
      if (body.expected_base_commit_sha === "badcommit") {
        return new Response(
          JSON.stringify({ detail: { code: "base_commit_mismatch", message: "Commit mismatch" } }),
          { status: 409, headers: { "Content-Type": "application/json" } },
        );
      }
      if (body.comment === "dup") {
        return new Response(
          JSON.stringify({
            detail: { code: "duplicate_approval", message: "Run already has a finalized approval decision ('approved')." },
          }),
          { status: 409, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          run_id: "892628f7-3d5b-4ab3-b063-4c9a95ef1452",
          approval_id: "11111111-1111-1111-1111-111111111111",
          repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
          base_branch: "master",
          base_commit_sha: body.expected_base_commit_sha,
          patch_sha256: body.expected_patch_sha256,
          changed_files: ["tests/test_atomicwrites.py"],
          status: body.decision,
          decision: body.decision,
          actor: "operator",
          comment: body.comment ?? "",
          decided_at: "2026-12-08T06:20:00Z",
          expires_at: "2026-12-09T06:20:00Z",
          stale_reason: null,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const approved = await submitRunApproval("892628f7-3d5b-4ab3-b063-4c9a95ef1452", {
      decision: "approved",
      comment: "Looks clean",
      expected_patch_sha256: PATCH_SHA,
      expected_base_commit_sha: COMMIT_SHA,
    });
    assert.equal(approved.status, "approved");
    assert.equal(approved.actor, "operator");

    const rejected = await submitRunApproval("892628f7-3d5b-4ab3-b063-4c9a95ef1452", {
      decision: "rejected",
      comment: "Needs edge case test",
      expected_patch_sha256: PATCH_SHA,
      expected_base_commit_sha: COMMIT_SHA,
    });
    assert.equal(rejected.status, "rejected");
    assert.equal(rejected.comment, "Needs edge case test");

    await assert.rejects(
      () =>
        submitRunApproval("892628f7-3d5b-4ab3-b063-4c9a95ef1452", {
          decision: "approved",
          expected_patch_sha256: "1".repeat(64),
          expected_base_commit_sha: COMMIT_SHA,
        }),
      (err) => {
        assert.ok(err instanceof RunApiError && err.code === "patch_hash_mismatch");
        const formatted = formatApprovalError(err);
        assert.equal(formatted.requiresRefresh, true);
        assert.match(formatted.message, /Refresh the review/i);
        return true;
      },
    );

    await assert.rejects(
      () =>
        submitRunApproval("892628f7-3d5b-4ab3-b063-4c9a95ef1452", {
          decision: "approved",
          expected_patch_sha256: PATCH_SHA,
          expected_base_commit_sha: "badcommit",
        }),
      (err) => {
        const formatted = formatApprovalError(err);
        assert.equal(formatted.requiresRefresh, true);
        return err instanceof RunApiError && err.code === "base_commit_mismatch";
      },
    );

    await assert.rejects(
      () =>
        submitRunApproval("892628f7-3d5b-4ab3-b063-4c9a95ef1452", {
          decision: "rejected",
          comment: "dup",
          expected_patch_sha256: PATCH_SHA,
          expected_base_commit_sha: COMMIT_SHA,
        }),
      (err) => {
        const formatted = formatApprovalError(err);
        assert.equal(formatted.requiresRefresh, true);
        return err instanceof RunApiError && err.code === "duplicate_approval";
      },
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
