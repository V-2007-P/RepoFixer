export type ConnectionStatus =
  | "disconnected"
  | "pending_installation"
  | "connected"
  | "revoked";

export interface InstallationView {
  installation_id: number;
  account_login: string;
  account_type: string;
  status: string;
}

export interface AuthMeResponse {
  authenticated: boolean;
  user_id?: string | null;
  github_login?: string | null;
  display_name?: string;
  avatar_url?: string;
  auth_method?: string | null;
  connection_status: ConnectionStatus;
  csrf_token?: string | null;
  installations: InstallationView[];
  github_app_configured: boolean;
  local_dev_auth_enabled: boolean;
}

export interface InstallationRepositoryItem {
  id: number;
  full_name: string;
  private: boolean;
  default_branch: string;
  html_url: string;
  clone_url: string;
}

export interface InstallationRepositoryListResponse {
  items: InstallationRepositoryItem[];
  connection_status: ConnectionStatus;
}

let cachedCsrfToken: string | null = null;
let pendingAuthMe: Promise<AuthMeResponse> | null = null;

export function getCachedCsrfToken(): string | null {
  if (cachedCsrfToken) return cachedCsrfToken;
  return (globalThis as { __repofixerCsrfToken?: string | null }).__repofixerCsrfToken ?? null;
}

export function setCachedCsrfToken(token: string | null | undefined): void {
  cachedCsrfToken = token ?? null;
  (globalThis as { __repofixerCsrfToken?: string | null }).__repofixerCsrfToken = cachedCsrfToken;
}

export function withCsrfHeaders(base: Record<string, string> = {}): Record<string, string> {
  const token = getCachedCsrfToken();
  if (!token) return base;
  return { ...base, "X-CSRF-Token": token };
}

export async function fetchAuthMe(): Promise<AuthMeResponse> {
  const res = await fetch("/api/auth/me", { cache: "no-store" });
  const data = (await res.json()) as AuthMeResponse;
  setCachedCsrfToken(data.csrf_token);
  return data;
}

export async function ensureCsrfToken(): Promise<string | null> {
  const existing = getCachedCsrfToken();
  if (existing) return existing;
  if (!pendingAuthMe) {
    pendingAuthMe = fetchAuthMe().finally(() => {
      pendingAuthMe = null;
    });
  }
  const me = await pendingAuthMe;
  return me.csrf_token ?? null;
}

export async function startGitHubAuth(redirectTo = "/repositories"): Promise<string> {
  const res = await fetch(`/api/auth/github/start?redirect_to=${encodeURIComponent(redirectTo)}`, {
    cache: "no-store",
  });
  const data = (await res.json()) as { authorize_url?: string; detail?: { message?: string }; message?: string };
  if (!res.ok || !data.authorize_url) {
    throw new Error(data.detail?.message ?? data.message ?? "Failed to start GitHub authorization.");
  }
  return data.authorize_url;
}

export async function startGitHubInstall(redirectTo = "/repositories"): Promise<string> {
  const res = await fetch(`/api/auth/github/install?redirect_to=${encodeURIComponent(redirectTo)}`, {
    cache: "no-store",
  });
  const data = (await res.json()) as { install_url?: string; detail?: { message?: string }; message?: string };
  if (!res.ok || !data.install_url) {
    throw new Error(data.detail?.message ?? data.message ?? "Failed to start GitHub App installation.");
  }
  return data.install_url;
}

export async function fetchInstallationRepositories(): Promise<InstallationRepositoryListResponse> {
  const res = await fetch("/api/auth/github/repositories", { cache: "no-store" });
  if (!res.ok) {
    throw new Error("Failed to load installation repositories.");
  }
  return (await res.json()) as InstallationRepositoryListResponse;
}

export async function disconnectGitHub(): Promise<void> {
  const res = await fetch("/api/auth/github/disconnect", {
    method: "POST",
    headers: withCsrfHeaders(),
  });
  if (!res.ok) {
    throw new Error("Failed to disconnect GitHub.");
  }
}

export async function logoutSession(): Promise<void> {
  await fetch("/api/auth/logout", {
    method: "POST",
    headers: withCsrfHeaders(),
  });
  setCachedCsrfToken(null);
}
