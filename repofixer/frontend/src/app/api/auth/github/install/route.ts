import { NextRequest } from "next/server";
import { proxyToBackend } from "@/lib/backend-proxy";

export async function GET(req: NextRequest) {
  const redirectTo = req.nextUrl.searchParams.get("redirect_to") ?? "/repositories";
  return proxyToBackend(`/api/v1/auth/github/install?redirect_to=${encodeURIComponent(redirectTo)}`, {
    method: "GET",
  });
}
