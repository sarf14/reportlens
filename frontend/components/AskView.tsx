"use client";

import { useEffect, useState } from "react";
import { api, type AskResponse } from "@/lib/api";
import { Badge, Card, Spinner } from "./ui";

const CONF: Record<string, "emerald" | "amber" | "rose"> = { high: "emerald", medium: "amber", low: "rose" };

export function AskView({ llmReady, documents }: { llmReady: boolean; documents?: Record<string, string[]> }) {
  const firstCompany = documents ? Object.keys(documents)[0] : undefined;
  const suggested = firstCompany
    ? `How did ${firstCompany}'s revenue from operations change year on year?`
    : "How did the company's revenue from operations change year on year?";
  const [q, setQ] = useState(suggested);
  const [touched, setTouched] = useState(false);
  const [out, setOut] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Once the loaded documents are known, suggest a question naming a real company
  // (unless the user has already edited the box).
  useEffect(() => {
    if (!touched) setQ(suggested);
  }, [suggested, touched]);

  async function run() {
    if (!q.trim()) return;
    setLoading(true);
    setError("");
    setOut(null);
    try {
      setOut(await api.ask(q));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  if (!llmReady) {
    return (
      <p className="rounded-xl bg-amber-50 px-4 py-3 text-sm text-amber-800">
        The agent needs an LLM. Set <code className="font-mono">LLM_API_KEY</code> / <code className="font-mono">LLM_BASE_URL</code> /{" "}
        <code className="font-mono">LLM_MODEL</code> on the backend (any OpenAI-compatible endpoint: Groq, Gemini, DeepSeek…). The Search tab works without it.
      </p>
    );
  }

  const a = out?.answer;

  return (
    <div className="space-y-4">
      <textarea
        value={q}
        onChange={(e) => { setTouched(true); setQ(e.target.value); }}
        rows={2}
        placeholder="Ask a question about the loaded reports…"
        className="w-full resize-y rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
      />
      <div className="flex items-center gap-3">
        <button
          onClick={run}
          disabled={loading}
          className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {loading ? "Thinking…" : "Ask"}
        </button>
        {loading && <Spinner label="Research → search → calculate → verify…" />}
      </div>

      {error && <p className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}

      {a && (
        <Card className="p-5">
          <div className="mb-3 flex items-center gap-2">
            <Badge tone={CONF[a.confidence]}>confidence: {a.confidence}</Badge>
            {out && <span className="text-xs text-slate-400">answered in {out.latency_s}s</span>}
          </div>
          <p className="text-lg font-medium leading-relaxed text-slate-900">{a.answer}</p>

          {a.claims.length > 0 && (
            <div className="mt-5">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">Claims &amp; citations</h4>
              <ol className="space-y-2">
                {a.claims.map((c, i) => (
                  <li key={i} className="rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2 text-sm">
                    <span className="text-slate-800">{c.text}</span>
                    <div className="mt-1 flex flex-wrap gap-1.5">
                      {c.citations.map((cid) => (
                        <Badge key={cid} tone="indigo">{out?.sources[cid] ?? cid}</Badge>
                      ))}
                    </div>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {a.calculations.length > 0 && (
            <div className="mt-5">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">Calculations</h4>
              <div className="space-y-1">
                {a.calculations.map((c, i) => (
                  <code key={i} className="block rounded-md bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-100">{c}</code>
                ))}
              </div>
            </div>
          )}

          {a.unsupported_claims.length > 0 && (
            <div className="mt-5 rounded-lg bg-rose-50 p-3">
              <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-rose-600">⚠ Flagged by verifier</h4>
              <ul className="list-inside list-disc text-sm text-rose-700">
                {a.unsupported_claims.map((u, i) => (
                  <li key={i}>{u}</li>
                ))}
              </ul>
            </div>
          )}

          {out && out.trace.length > 0 && (
            <details className="mt-4">
              <summary className="cursor-pointer text-xs font-medium text-slate-400 hover:text-slate-600">Agent trace</summary>
              <pre className="scroll-thin mt-2 max-h-72 overflow-auto rounded-lg bg-slate-900 p-3 text-xs text-slate-200">
                {JSON.stringify(out.trace, null, 2)}
              </pre>
            </details>
          )}
        </Card>
      )}
    </div>
  );
}
