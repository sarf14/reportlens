"use client";

import { useState } from "react";
import { api, type Hit } from "@/lib/api";
import { Badge, Card, Spinner } from "./ui";

export function SearchView() {
  const [query, setQuery] = useState("revenue from operations");
  const [k, setK] = useState(6);
  const [rerank, setRerank] = useState(false);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});

  async function run() {
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.search({ query, k, rerank });
      setHits(res.hits);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run()}
          placeholder="Search the reports, e.g. total borrowings"
          className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
        />
        <button
          onClick={run}
          disabled={loading}
          className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {loading ? "Searching…" : "Search"}
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-sm text-slate-600">
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} className="accent-indigo-600" />
          Cross-encoder reranker
        </label>
        <label className="flex items-center gap-2">
          Results
          <input
            type="range" min={1} max={10} value={k}
            onChange={(e) => setK(Number(e.target.value))}
            className="accent-indigo-600"
          />
          <span className="w-4 tabular-nums">{k}</span>
        </label>
      </div>

      {loading && <Spinner label="Running hybrid retrieval…" />}
      {error && <p className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}
      {hits && hits.length === 0 && <p className="text-sm text-slate-500">No results — try another query.</p>}

      <div className="space-y-3">
        {hits?.map((h, i) => {
          const id = h.chunk_id + i;
          const isOpen = open[id];
          return (
            <Card key={id} className="overflow-hidden">
              <button
                onClick={() => setOpen((o) => ({ ...o, [id]: !o[id] }))}
                className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span className="text-xs font-semibold text-slate-400">{i + 1}</span>
                  <span className="truncate text-sm font-medium text-slate-800">{h.citation}</span>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <Badge tone={h.kind === "table" ? "indigo" : "slate"}>{h.kind === "table" ? "📋 table" : "📝 text"}</Badge>
                  {h.sources.map((s) => (
                    <Badge key={s} tone="emerald">{s}</Badge>
                  ))}
                  <span className="text-xs tabular-nums text-slate-400">{h.score.toFixed(3)}</span>
                  <span className="text-slate-300">{isOpen ? "▲" : "▼"}</span>
                </div>
              </button>
              {isOpen && (
                <pre className="scroll-thin max-h-80 overflow-auto whitespace-pre-wrap border-t border-slate-100 bg-slate-50/70 px-4 py-3 text-xs leading-relaxed text-slate-700">
                  {h.text}
                </pre>
              )}
            </Card>
          );
        })}
      </div>
    </div>
  );
}
