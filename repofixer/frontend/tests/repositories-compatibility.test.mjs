import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

test("compatibility proxy route validates UUID and proxies safely without exposing tokens", () => {
  const routeSrc = fs.readFileSync(
    path.join(frontendRoot, "src/app/api/repositories/[repositoryId]/compatibility/route.ts"),
    "utf8",
  );
  assert.match(routeSrc, /isValidUuid\(repositoryId\)/);
  assert.match(routeSrc, /proxyToBackend\(`\/api\/v1\/repositories\/\$\{repositoryId\}\/compatibility/);
  assert.equal(routeSrc.includes("REPOFIXER_API_TOKEN"), false);
});

test("getRepositoryCompatibility fetches compatibility endpoint and parses payload", async () => {
  const { getRepositoryCompatibility } = await import("../src/lib/repositories-client.ts");
  const repoId = "aa46f392-2d27-4992-860b-70f9632fe6ec";
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url) => {
      assert.equal(url, `/api/repositories/${repoId}/compatibility?refresh=true`);
      return new Response(
        JSON.stringify({
          repository_id: repoId,
          commit_sha: "4183999d9b7e81af85dee070d5311299bdf5164c",
          profile: {
            languages: [{ name: "Python", file_count: 4, byte_count: 1200, percentage: 100 }],
            language_distribution: { Python: 100 },
            frameworks: [],
            dependency_manifests: ["setup.cfg"],
            package_managers: ["pip"],
            test_frameworks: ["pytest"],
            test_config_files: ["setup.cfg"],
            layout_indicators: ["tests_dir"],
            risk_indicators: [],
            confidence: "high",
            evidence: ["4 Python file(s)"],
          },
          report: {
            status: "partially_supported",
            language_detection: "supported",
            code_analysis: "supported",
            patch_generation: "supported",
            test_execution: "blocked",
            supported_capabilities: ["Python language detection"],
            unsupported_capabilities: ["Isolated M4 Docker test execution"],
            missing_requirements: ["Trusted pytest Docker image"],
            m4_ready: false,
            detected_execution_strategy: "pytest",
            diagnostics: ["M4 blocked"],
            blocking_reasons: ["EXECUTION_DOCKER_IMAGE is default slim"],
            remediation_hints: ["Set EXECUTION_DOCKER_IMAGE"],
          },
          analyzed_at: "2026-12-08T08:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const result = await getRepositoryCompatibility(repoId, true);
    assert.equal(result.report.status, "partially_supported");
    assert.equal(result.report.m4_ready, false);
    assert.equal(result.profile.languages[0].name, "Python");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("repositories page renders compatibility status, M4 readiness, blocking reasons, and hints", () => {
  const pageSrc = fs.readFileSync(
    path.join(frontendRoot, "src/app/repositories/page.tsx"),
    "utf8",
  );
  assert.match(pageSrc, /getRepositoryCompatibility/);
  assert.match(pageSrc, /M4 Ready/);
  assert.match(pageSrc, /M4 Blocked/);
  assert.match(pageSrc, /Inspect Compatibility/);
  assert.match(pageSrc, /blocking_reasons/);
  assert.match(pageSrc, /remediation_hints/);
});
