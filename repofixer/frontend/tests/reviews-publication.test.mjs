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

const RUN_ID = "892628f7-3d5b-4ab3-b063-4c9a95ef1452";
const APPROVAL_ID = "11111111-1111-1111-1111-111111111111";
const PATCH_SHA = "c76f5ca490cac3a08035ef4a46ac652cd36897fe6777d133d34be7a1874e4e4b";
const COMMIT_SHA = "4183999d9b7e81af85dee070d5311299bdf5164c";

function makeDetail(overrides = {}) {
  return {
    run_id: RUN_ID,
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
    run_id: RUN_ID,
    repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
    commit_sha: COMMIT_SHA,
    run_status: "completed",
    patch_sha256: PATCH_SHA,
    execution: {
      run_id: RUN_ID,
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
    approval: {
      run_id: RUN_ID,
      approval_id: APPROVAL_ID,
      repository_id: "aa46f392-2d27-4992-860b-70f9632fe6ec",
      base_branch: "master",
      base_commit_sha: COMMIT_SHA,
      patch_sha256: PATCH_SHA,
      changed_files: ["tests/test_atomicwrites.py"],
      status: "approved",
      decision: "approved",
      actor: "operator",
      comment: "Verified",
      decided_at: "2026-12-08T06:20:00Z",
      expires_at: "2099-12-09T06:20:00Z",
      stale_reason: null,
    },
    publication: null,
    ...overrides,
  };
}

test("publish proxy route validates UUID, validates PublishRunRequest fields, strips actor, and proxies", () => {
  const routeSrc = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/runs/[runId]/publish/route.ts"),
    "utf8",
  );
  assert.match(routeSrc, /isValidUuid\(runId\)/);
  assert.match(routeSrc, /isValidUuid\(input\.expected_approval_id\.trim\(\)\)/);
  assert.match(routeSrc, /SHA256_RE\.test\(input\.expected_patch_sha256\.trim\(\)\)/);
  assert.match(routeSrc, /isValidCommitSelector\(input\.expected_base_commit_sha\)/);
  assert.match(routeSrc, /proxyToBackend\(`\/api\/v1\/runs\/\$\{runId\}\/publish`/);
  assert.equal(routeSrc.includes("input.actor"), false);
  assert.equal(routeSrc.includes("GITHUB_TOKEN"), false);
});

test("getPublicationEligibility enforces approval, hash/commit freshness, and completed-publication check", async () => {
  const { getPublicationEligibility } = await import("../src/lib/reviews-client.ts");
  const nowMs = Date.parse("2026-12-08T12:00:00Z");

  assert.equal(getPublicationEligibility(makeDetail(), makeReview(), nowMs).eligible, true);

  // Missing approval
  const noApproval = getPublicationEligibility(makeDetail(), makeReview({ approval: null }), nowMs);
  assert.equal(noApproval.eligible, false);
  assert.match(noApproval.reason ?? "", /human approval/i);

  // Rejected / stale / expired approval
  const rejected = getPublicationEligibility(
    makeDetail(),
    makeReview({ approval: { ...makeReview().approval, status: "rejected" } }),
    nowMs,
  );
  assert.equal(rejected.eligible, false);

  const expired = getPublicationEligibility(
    makeDetail(),
    makeReview({ approval: { ...makeReview().approval, expires_at: "2026-12-08T11:59:59Z" } }),
    nowMs,
  );
  assert.equal(expired.eligible, false);
  assert.match(expired.reason ?? "", /expired/i);

  // Stale patch or base commit mismatch
  const stalePatch = getPublicationEligibility(
    makeDetail(),
    makeReview({ approval: { ...makeReview().approval, patch_sha256: "0".repeat(64) } }),
    nowMs,
  );
  assert.equal(stalePatch.eligible, false);
  assert.match(stalePatch.reason ?? "", /patch SHA-256/i);

  const staleCommit = getPublicationEligibility(
    makeDetail(),
    makeReview({ approval: { ...makeReview().approval, base_commit_sha: "deadbeef1234" } }),
    nowMs,
  );
  assert.equal(staleCommit.eligible, false);
  assert.match(staleCommit.reason ?? "", /base commit/i);

  // Existing completed publication
  const alreadyPublished = getPublicationEligibility(
    makeDetail(),
    makeReview({ publication: { status: "completed", pull_request_number: 42 } }),
    nowMs,
  );
  assert.equal(alreadyPublished.eligible, false);
  assert.match(alreadyPublished.reason ?? "", /already been published/i);

  const inProgress = getPublicationEligibility(
    makeDetail(),
    makeReview({ publication: { status: "in_progress" } }),
    nowMs,
  );
  assert.equal(inProgress.eligible, false);
});

test("publishPatchRun sends PublishRunRequest and formatPublicationError handles conflicts and failures", async () => {
  const { publishPatchRun, formatPublicationError } = await import("../src/lib/reviews-client.ts");
  const { RunApiError } = await import("../src/lib/runs-client.ts");

  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url, init) => {
      assert.equal(url, `/api/runs/${RUN_ID}/publish`);
      assert.equal(init?.method, "POST");
      const body = JSON.parse(String(init?.body));
      assert.deepEqual(Object.keys(body).sort(), [
        "expected_approval_id",
        "expected_base_commit_sha",
        "expected_patch_sha256",
      ]);

      if (body.expected_patch_sha256 === "1".repeat(64)) {
        return new Response(
          JSON.stringify({ detail: { code: "patch_hash_mismatch", message: "Patch hash mismatch" } }),
          { status: 409, headers: { "Content-Type": "application/json" } },
        );
      }
      if (body.expected_base_commit_sha === "deadbeef1234") {
        return new Response(
          JSON.stringify({ detail: { code: "publication_in_progress", message: "In progress" } }),
          { status: 409, headers: { "Content-Type": "application/json" } },
        );
      }
      if (body.expected_approval_id === "22222222-2222-2222-2222-222222222222") {
        return new Response(
          JSON.stringify({ detail: { code: "publication_failed", message: "GitHub push failed" } }),
          { status: 502, headers: { "Content-Type": "application/json" } },
        );
      }

      return new Response(
        JSON.stringify({
          run_id: RUN_ID,
          approval_id: APPROVAL_ID,
          status: "published",
          branch_name: "repofixer/run-892628f7-c76f5ca4",
          base_branch: "master",
          commit_sha: "abc1234",
          pull_request_number: 42,
          pull_request_url: "https://github.com/untitaker/python-atomicwrites/pull/42",
          failure_reason: null,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const ok = await publishPatchRun(RUN_ID, {
      expected_approval_id: APPROVAL_ID,
      expected_patch_sha256: PATCH_SHA,
      expected_base_commit_sha: COMMIT_SHA,
    });
    assert.equal(ok.status, "published");
    assert.equal(ok.pull_request_number, 42);

    await assert.rejects(
      () =>
        publishPatchRun(RUN_ID, {
          expected_approval_id: APPROVAL_ID,
          expected_patch_sha256: "1".repeat(64),
          expected_base_commit_sha: COMMIT_SHA,
        }),
      (err) => {
        const formatted = formatPublicationError(err);
        assert.equal(formatted.requiresRefresh, true);
        return err instanceof RunApiError && err.code === "patch_hash_mismatch";
      },
    );

    await assert.rejects(
      () =>
        publishPatchRun(RUN_ID, {
          expected_approval_id: APPROVAL_ID,
          expected_patch_sha256: PATCH_SHA,
          expected_base_commit_sha: "deadbeef1234",
        }),
      (err) => {
        const formatted = formatPublicationError(err);
        assert.equal(formatted.requiresRefresh, true);
        return err instanceof RunApiError && err.code === "publication_in_progress";
      },
    );

    await assert.rejects(
      () =>
        publishPatchRun(RUN_ID, {
          expected_approval_id: "22222222-2222-2222-2222-222222222222",
          expected_patch_sha256: PATCH_SHA,
          expected_base_commit_sha: COMMIT_SHA,
        }),
      (err) => {
        const formatted = formatPublicationError(err);
        assert.equal(formatted.requiresRefresh, true);
        assert.match(formatted.message, /GitHub publication failed/i);
        return err instanceof RunApiError && err.code === "publication_failed";
      },
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("reviews page includes GitHub Publication section, confirmation dialog, status states, and PR link", () => {
  const pageSrc = fs.readFileSync(path.join(frontendRoot, "src/app/reviews/page.tsx"), "utf8");
  assert.match(pageSrc, /Stage 3 · Review & Publish/);
  assert.match(pageSrc, /GitHub Publication/);
  assert.match(pageSrc, /Create Pull Request/);
  assert.match(pageSrc, /Confirm GitHub Pull Request Publication/);
  assert.match(pageSrc, /Confirm Create Pull Request/);
  assert.match(pageSrc, /publishPatchRun/);
  assert.match(pageSrc, /getPublicationEligibility/);
  assert.match(pageSrc, /Ready to Publish/);
  assert.match(pageSrc, /Not Eligible/);
  assert.match(pageSrc, /Stale Approval/);
  assert.match(pageSrc, /publication\.pull_request_url/);
  assert.match(pageSrc, /target="_blank"/);
  assert.match(pageSrc, /rel="noopener noreferrer"/);
});
