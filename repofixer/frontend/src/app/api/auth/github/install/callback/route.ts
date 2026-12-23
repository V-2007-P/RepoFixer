import { NextRequest, NextResponse } from "next/server";
import { forwardHeadersToBackend, getBackendBaseUrl } from "@/lib/backend-proxy";

export async function GET(req: NextRequest) {
  const baseUrl = getBackendBaseUrl();
  const query = req.nextUrl.searchParams.toString();
  const reqHeaders = await forwardHeadersToBackend(false);
  try {
    const upstream = await fetch(`${baseUrl}/api/v1/auth/github/install/callback?${query}`, {
      method: "GET",
      headers: reqHeaders,
      cache: "no-store",
    });
    const payload = (await upstream.json().catch(() => ({}))) as {
      redirect_to?: string;
      detail?: { message?: string };
      message?: string;
    };
    const origin = req.nextUrl.origin;
    if (!upstream.ok) {
      const msg = payload.detail?.message ?? payload.message ?? "GitHub App installation failed.";
      return NextResponse.redirect(`${origin}/repositories?auth_error=${encodeURIComponent(msg)}`);
    }
    return NextResponse.redirect(`${origin}${payload.redirect_to || "/repositories"}`);
  } catch {
    return NextResponse.redirect(
      `${req.nextUrl.origin}/repositories?auth_error=${encodeURIComponent("Backend unavailable during installation callback.")}`,
    );
  }
}
