import { proxyToBackend } from "@/lib/backend-proxy";

export async function POST() {
  return proxyToBackend("/api/v1/auth/github/disconnect", { method: "POST" });
}
