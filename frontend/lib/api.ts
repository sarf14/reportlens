// Typed client for the ReportLens FastAPI backend (reportlens/server.py).
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Hit = {
  chunk_id: string;
  citation: string;
  company: string;
  fiscal_year: string;
  page: number;
  kind: "text" | "table";
  score: number;
  sources: string[];
  text: string;
};

export type Claim = { text: string; citations: string[] };
export type Answer = {
  answer: string;
  claims: Claim[];
  calculations: string[];
  confidence: "high" | "medium" | "low";
  unsupported_claims: string[];
};
export type AskResponse = {
  answer: Answer;
  sources: Record<string, string>;
  trace: Array<Record<string, unknown>>;
  latency_s: number;
};
export type Health = { ok: boolean; llm: boolean; source: string };
export type DocumentsResponse = { documents: Record<string, string[]>; source: string };
export type UploadResponse = { chunks: number; tables: number; documents: Record<string, string[]> };

async function detail(r: Response): Promise<string> {
  try {
    const j = await r.json();
    return (j.detail as string) ?? r.statusText;
  } catch {
    return r.statusText;
  }
}

async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await detail(r));
  return r.json() as Promise<T>;
}

export const api = {
  health: () => fetch(`${API_URL}/health`).then((r) => r.json() as Promise<Health>),
  documents: () => fetch(`${API_URL}/documents`).then((r) => r.json() as Promise<DocumentsResponse>),
  search: (body: {
    query: string;
    company?: string;
    fiscal_year?: string;
    k?: number;
    rerank?: boolean;
  }) => postJSON<{ hits: Hit[] }>("/search", body),
  ask: (question: string) => postJSON<AskResponse>("/ask", { question }),
  async upload(files: File[], company: string, fiscal_year: string): Promise<UploadResponse> {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("company", company);
    fd.append("fiscal_year", fiscal_year);
    const r = await fetch(`${API_URL}/upload`, { method: "POST", body: fd });
    if (!r.ok) throw new Error(await detail(r));
    return r.json() as Promise<UploadResponse>;
  },
};
