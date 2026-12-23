import { headers } from "next/headers";
import { NextResponse } from "next/server";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isValidUuid(value: string): boolean {
  return UUID_RE.test(value);
}

export function getBackendBaseUrl(): string {
  return (process.env.REPOFIXER_BACKEND_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
}

export async function forwardHeadersToBackend(includeBody: boolean): Promise<Record<string, string>> {
  const result: Record<string, string> = {
    Accept: "application/json",
  };
  let cookieHeader = "";
  let csrfHeader = "";
  try {
    const incoming = await headers();
    cookieHeader = incoming.get("cookie") ?? "";
    csrfHeader = incoming.get("x-csrf-token") ?? "";
  } catch {
    // Outside request context (e.g. unit tests)
  }

  if (cookieHeader) {
    result.Cookie = cookieHeader;
  }
  if (csrfHeader) {
    result["X-CSRF-Token"] = csrfHeader;
  }
  const hasSessionCookie = cookieHeader.includes("repofixer_session=");
  const allowDevBearer =
    process.env.REPOFIXER_ENV !== "production" && process.env.ALLOW_LOCAL_DEV_AUTH !== "false";
  const token = process.env.REPOFIXER_API_TOKEN ?? "";
  if (!hasSessionCookie && allowDevBearer && token) {
    result.Authorization = `Bearer ${token}`;
  }
  if (includeBody) {
    result["Content-Type"] = "application/json";
  }
  return result;
}

export async function proxyToBackend(
  path: string,
  init: { method: "GET" | "POST" | "DELETE"; body?: string },
): Promise<NextResponse> {
  const baseUrl = getBackendBaseUrl();
  const requestHeaders = await forwardHeadersToBackend(init.body !== undefined);

  try {
    const upstream = await fetch(`${baseUrl}${path}`, {
      method: init.method,
      headers: requestHeaders,
      body: init.body,
      cache: "no-store",
    });
    const text = await upstream.text();
    let payload: unknown;
    try {
      payload = text ? JSON.parse(text) : {};
    } catch {
      payload = { code: "upstream_error", message: "Unexpected response from backend service." };
    }
    const responseHeaders = new Headers();
    const retryAfter = upstream.headers.get("retry-after");
    if (retryAfter) {
      responseHeaders.set("Retry-After", retryAfter);
    }
    const setCookie = upstream.headers.get("set-cookie");
    if (setCookie) {
      responseHeaders.append("Set-Cookie", setCookie);
    }
    return NextResponse.json(payload, { status: upstream.status, headers: responseHeaders });
  } catch {
    return NextResponse.json(
      { code: "backend_unavailable", message: "Local RepoFixer backend is not reachable." },
      { status: 503 },
    );
  }
}
