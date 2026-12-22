import type { MetaResponse, PolicyName, SimSnapshot } from "./types";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchMeta(): Promise<MetaResponse> {
  return reqJson<MetaResponse>("/api/meta");
}

export function createSession(params: {
  slot: number;
  policy: PolicyName;
  seed: number;
  num_vehicles: number;
  backhaul_mbps: number;
  include_cloud: boolean;
  model_seed?: number | null;
}): Promise<SimSnapshot> {
  return reqJson<SimSnapshot>("/api/session", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export function updatePolicy(
  sessionId: string,
  policy: PolicyName,
  modelSeed?: number | null
): Promise<SimSnapshot> {
  return reqJson<SimSnapshot>(`/api/session/${sessionId}/policy`, {
    method: "PATCH",
    body: JSON.stringify({ policy, model_seed: modelSeed ?? null }),
  });
}

export function stepSession(
  sessionId: string,
  opts: { action?: number; count?: number } = {}
): Promise<SimSnapshot> {
  return reqJson<SimSnapshot>(`/api/session/${sessionId}/step`, {
    method: "POST",
    body: JSON.stringify(opts),
  });
}
