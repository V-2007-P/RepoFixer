function withCsrfHeaders(base: Record<string, string> = {}): Record<string, string> {
  const token = (globalThis as { __repofixerCsrfToken?: string | null }).__repofixerCsrfToken;
  return token ? { ...base, "X-CSRF-Token": token } : base;
}

export type PreflightStatus =
  | "pending_scan"
  | "needs_user_input"
  | "provisioning"
  | "baseline_failed"
  | "ready"
  | "failed";

export interface RepositoryPreflightProfile {
  preflight_id: string;
  repository_id: string;
  commit_sha: string;
  detected_python_version: string | null;
  selected_python_version: string;
  docker_image: string;
  project_root: string;
  candidate_project_roots: string[];
  candidate_python_versions: string[];
  manifests_found: string[];
  dependency_fingerprint: string;
  selected_test_command_id: string | null;
  candidate_test_commands: string[];
  baseline_status: "not_run" | "no_tests" | "passed" | "failed" | "infrastructure_error";
  baseline_passing_tests: string[];
  baseline_failing_tests: string[];
  baseline_acknowledged: boolean;
  baseline_stdout_excerpt: string;
  env_cache_key: string | null;
  status: PreflightStatus;
  pending_decisions: string[];
  pending_action_approval_ids: string[];
  error_code: string | null;
  error_message: string | null;
}

export interface RunPreflightInput {
  selected_python_version?: string | null;
  selected_project_root?: string | null;
  selected_test_command_id?: string | null;
  acknowledge_baseline_failures?: boolean;
}

export async function getRepositoryPreflight(
  repositoryId: string,
): Promise<RepositoryPreflightProfile | null> {
  const res = await fetch(`/api/repositories/${repositoryId}/preflight`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error("Failed to load repository preflight state.");
  }
  const data = (await res.json()) as { profile?: RepositoryPreflightProfile | null };
  return data.profile ?? null;
}

export async function runRepositoryPreflight(
  repositoryId: string,
  input: RunPreflightInput = {},
): Promise<RepositoryPreflightProfile> {
  const res = await fetch(`/api/repositories/${repositoryId}/preflight`, {
    method: "POST",
    headers: withCsrfHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(input),
  });
  const data = (await res.json()) as {
    profile?: RepositoryPreflightProfile;
    detail?: { message?: string };
    message?: string;
  };
  if (!res.ok || !data.profile) {
    throw new Error(data.detail?.message ?? data.message ?? "Preflight execution failed.");
  }
  return data.profile;
}
