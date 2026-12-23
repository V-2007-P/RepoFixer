import { NextRequest, NextResponse } from "next/server";
import { forwardHeadersToBackend, getBackendBaseUrl } from "@/lib/backend-proxy";

export async function GET(req: NextRequest) {
  const baseUrl = getBackendBaseUrl();
  const query = req.nextUrl.searchParams.toString();
  const reqHeaders = await forwardHeadersToBackend(false);
  try {
    const upstream = await fetch(`${baseUrl}/api/v1/auth/github/callback?${query}`, {
      method: "GET",
      headers: reqHeaders,
      cache: "no-store",
    });
    const payload = (await upstream.json().catch(() => ({}))) as {
      redirect_to?: string;
      install_url?: string | null;
      detail?: { message?: string };
      message?: string;
    };
    const origin = req.nextUrl.origin;
    if (!upstream.ok) {
      const msg = payload.detail?.message ?? payload.message ?? "GitHub authorization failed.";
      return NextResponse.redirect(`${origin}/repositories?auth_error=${encodeURIComponent(msg)}`);
    }
    const target = payload.install_url || `${origin}${payload.redirect_to || "/repositories"}`;
    const resp = NextResponse.redirect(target);
    const setCookie = upstream.headers.get("set-cookie");
    if (setCookie) {
      resp.headers.append("Set-Cookie", setCookie);
    }
    return resp;
  } catch {
    return NextResponse.redirect(
      `${req.nextUrl.origin}/repositories?auth_error=${encodeURIComponent("Backend unavailable during GitHub callback.")}`,
    );
  }
}
