import { proxyToBackend } from "@/lib/backend-proxy";

export async function GET() {
  return proxyToBackend("/api/v1/auth/github/repositories", { method: "GET" });
}
