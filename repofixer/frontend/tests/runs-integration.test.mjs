import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

test("client bundles never reference REPOFIXER_API_TOKEN or direct FastAPI URL", () => {
  const clientFiles = [
    path.join(frontendRoot, "src/lib/runs-client.ts"),
    path.join(frontendRoot, "src/lib/repositories-client.ts"),
    path.join(frontendRoot, "src/app/runs/page.tsx"),
  ];
  for (const filePath of clientFiles) {
    const src = fs.readFileSync(filePath, "utf8");
    assert.equal(src.includes("REPOFIXER_API_TOKEN"), false, `${filePath} must not reference REPOFIXER_API_TOKEN`);
    assert.equal(src.includes("127.0.0.1:8000"), false, `${filePath} must not call FastAPI directly`);
  }
});

test("runs proxy routes enforce UUID validation and server-side proxyToBackend", () => {
  const repoRunsRoute = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/repositories/[repositoryId]/runs/route.ts"),
    "utf8",
  );
  const runsListRoute = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/runs/route.ts"),
    "utf8",
  );
  const runDetailRoute = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/runs/[runId]/route.ts"),
    "utf8",
  );
  const quotaRoute = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/runs/quota/route.ts"),
    "utf8",
  );

  assert.match(repoRunsRoute, /isValidUuid\(repositoryId\)/);
  assert.match(repoRunsRoute, /proxyToBackend/);
  assert.match(runsListRoute, /isValidUuid\(repositoryId\)/);
  assert.match(runsListRoute, /parsed < 1 \|\| parsed > 200/);
  assert.match(runDetailRoute, /isValidUuid\(runId\)/);
  assert.match(quotaRoute, /proxyToBackend\("\/api\/v1\/runs\/quota"/);
});

test("runs-client parses responses and preserves Retry-After on 429", async () => {
  const { createPatchRun, listPatchRuns, getPatchRun, getGenerationQuota, RunApiError } = await import(
    "../src/lib/runs-client.ts"
  );

  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url, init) => {
      if (String(url).endsWith("/runs") && init?.method === "POST") {
        return new Response(
          JSON.stringify({ code: "generation_quota_exhausted", message: "Daily cap reached" }),
          { status: 429, headers: { "Content-Type": "application/json", "Retry-After": "120" } },
        );
      }
      if (String(url).startsWith("/api/runs?")) {
        return new Response(JSON.stringify({ items: [{ run_id: "r1", status: "completed" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (String(url) === "/api/runs/r1") {
        return new Response(JSON.stringify({ run_id: "r1", review_only: true, status: "completed" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (String(url) === "/api/runs/quota") {
        return new Response(JSON.stringify({ remaining_daily_budget: 249, daily_cap: 250 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    await assert.rejects(
      () => createPatchRun("11111111-1111-1111-1111-111111111111", { title: "T", description: "D" }),
      (err) => err instanceof RunApiError && err.status === 429 && err.retryAfterSeconds === 120,
    );

    const items = await listPatchRuns();
    assert.equal(items.length, 1);
    const detail = await getPatchRun("r1");
    assert.equal(detail.review_only, true);
    const quota = await getGenerationQuota();
    assert.equal(quota.remaining_daily_budget, 249);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("/runs page remains read-only preview without M5 approve/publish actions", () => {
  const runsPage = fs.readFileSync(path.join(frontendRoot, "src/app/runs/page.tsx"), "utf8");
  assert.match(runsPage, /Read-only candidate preview/);
  assert.match(runsPage, /MAX_POLL_CYCLES/);
  assert.match(runsPage, /selectedRunIdRef/);
  assert.match(runsPage, /new AbortController\(\)/);
  assert.match(runsPage, /controller\.abort\(\)/);
  assert.equal(runsPage.includes("create_pull_request"), false);
  assert.equal(runsPage.includes("/api/approvals"), false);
});

test("runs-client handles unexpected non-JSON HTML/text responses safely without leaking raw body", async () => {
  const { getPatchRun, listPatchRuns, RunApiError } = await import("../src/lib/runs-client.ts");
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url) => {
      if (String(url) === "/api/runs/bad-502") {
        return new Response("<html><body>502 Bad Gateway secret_internal</body></html>", {
          status: 502,
          headers: { "Content-Type": "text/html" },
        });
      }
      return new Response("not-json-200", {
        status: 200,
        headers: { "Content-Type": "text/plain" },
      });
    };

    await assert.rejects(
      () => getPatchRun("bad-502"),
      (err) =>
        err instanceof RunApiError &&
        err.code === "invalid_response" &&
        err.status === 502 &&
        !err.message.includes("<html>") &&
        !err.message.includes("secret_internal"),
    );

    await assert.rejects(
      () => listPatchRuns(),
      (err) =>
        err instanceof RunApiError &&
        err.code === "invalid_response" &&
        err.status === 200,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("getPatchRun forwards AbortSignal so obsolete detail requests cancel cleanly", async () => {
  const { getPatchRun } = await import("../src/lib/runs-client.ts");
  const originalFetch = globalThis.fetch;
  try {
    const controller = new AbortController();
    globalThis.fetch = async (_url, init) =>
      new Promise((_resolve, reject) => {
        if (init?.signal?.aborted) {
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });

    const pending = getPatchRun("run-old", controller.signal);
    controller.abort();
    await assert.rejects(pending, (err) => err instanceof DOMException && err.name === "AbortError");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("pollRunsSnapshot keeps Recent Runs and Run Details consistent on terminal failed/completed transitions", async () => {
  const { pollRunsSnapshot } = await import("../src/lib/runs-polling.ts");

  for (const terminalStatus of ["failed", "completed"]) {
    const controller = new AbortController();
    const snapshot = await pollRunsSnapshot({
      targetRunId: "run-1",
      getCurrentSelectedRunId: () => "run-1",
      signal: controller.signal,
      fetchRuns: async () => [
        {
          run_id: "run-1",
          repository_id: "repo-1",
          commit_sha: "abc",
          issue_title: "Add tests",
          status: terminalStatus,
          workflow_status: terminalStatus === "completed" ? "success" : "failed",
          attempts: 0,
          changed_paths: [],
          error_code: terminalStatus === "failed" ? "failed" : null,
          error_message: terminalStatus === "failed" ? "issue analysis failed" : null,
          created_at: "2026-12-05T11:23:20Z",
          updated_at: "2026-12-05T11:23:24Z",
        },
      ],
      fetchQuota: async () => ({
        requests_used_today: 1,
        daily_cap: 250,
        remaining_daily_budget: 249,
        requests_used_minute: 1,
        rpm_cap: 15,
        tokens_used_minute: 789,
        tpm_cap: 100000,
        last_reset_at: "2026-12-05T00:00:00Z",
      }),
      fetchDetail: async (id) => ({
        run_id: id,
        repository_id: "repo-1",
        commit_sha: "abc",
        issue_title: "Add tests",
        issue_url: null,
        status: terminalStatus,
        workflow_status: terminalStatus === "completed" ? "success" : "failed",
        attempts: 0,
        error_code: terminalStatus === "failed" ? "failed" : null,
        error_message: terminalStatus === "failed" ? "issue analysis failed" : null,
        failure_reason: terminalStatus === "failed" ? "issue analysis failed" : null,
        issue_analysis: null,
        evidence: [],
        investigation: null,
        plan: null,
        patch: null,
        validation: null,
        review_only: true,
        created_at: "2026-12-05T11:23:20Z",
        updated_at: "2026-12-05T11:23:24Z",
      }),
    });

    assert.ok(snapshot);
    assert.equal(snapshot.runs[0].status, terminalStatus);
    assert.equal(snapshot.detail?.status, terminalStatus);
  }
});

test("pollRunsSnapshot discards stale detail when selection changes or signal aborts", async () => {
  const { pollRunsSnapshot } = await import("../src/lib/runs-polling.ts");

  let activeSelection = "run-a";
  const controller = new AbortController();
  const snapshot = await pollRunsSnapshot({
    targetRunId: "run-a",
    getCurrentSelectedRunId: () => activeSelection,
    signal: controller.signal,
    fetchRuns: async () => [],
    fetchQuota: async () => null,
    fetchDetail: async (id) => {
      activeSelection = "run-b"; // user switched runs while in flight
      return { run_id: id, status: "failed" };
    },
  });

  assert.ok(snapshot);
  assert.equal(snapshot.detail, null);
  assert.equal(snapshot.detailRunId, null);

  const abortedController = new AbortController();
  abortedController.abort();
  const abortedSnapshot = await pollRunsSnapshot({
    targetRunId: "run-a",
    getCurrentSelectedRunId: () => "run-a",
    signal: abortedController.signal,
    fetchRuns: async () => [],
    fetchQuota: async () => ({
      requests_used_today: 0,
      daily_cap: 250,
      remaining_daily_budget: 250,
      requests_used_minute: 0,
      rpm_cap: 15,
      tokens_used_minute: 0,
      tpm_cap: 100000,
      last_reset_at: "2026-12-05T00:00:00Z",
    }),
    fetchDetail: async () => ({ run_id: "run-a" }),
  });
  assert.equal(abortedSnapshot, null);
});
