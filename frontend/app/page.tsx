"use client";

import { useCallback, useEffect, useState } from "react";
import { api, type DocumentsResponse, type Health } from "@/lib/api";
import { Badge, Card } from "@/components/ui";
import { SearchView } from "@/components/SearchView";
import { AskView } from "@/components/AskView";
import { Uploader } from "@/components/Uploader";

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [docs, setDocs] = useState<DocumentsResponse | null>(null);
  const [tab, setTab] = useState<"search" | "ask">("search");
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(() => {
    api.documents().then(setDocs).catch(() => setOffline(true));
    api.health().then(setHealth).catch(() => setOffline(true));
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  return (
    <main className="mx-auto w-full max-w-4xl flex-1 px-4 py-10 sm:py-14">
      {/* Hero */}
      <header className="mb-8 text-center">
        <h1 className="text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl">
          <span className="bg-gradient-to-r from-indigo-600 to-sky-500 bg-clip-text text-transparent">📊 ReportLens</span>
        </h1>
        <p className="mx-auto mt-3 max-w-2xl text-slate-600">
          Ask questions about companies&apos; annual reports and get answers <strong>cited to the exact page</strong>,
          with a deterministic verifier that checks every number against a source or a calculation.
        </p>
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
          <Badge tone="emerald">hybrid retrieval · Recall@5 0.96</Badge>
          <Badge tone="indigo">agentic · LangGraph</Badge>
          <Badge tone="slate">verified answers</Badge>
          <a href="https://github.com/sarf14/reportlens" target="_blank" rel="noreferrer">
            <Badge tone="slate">★ GitHub</Badge>
          </a>
        </div>
      </header>

      {offline && (
        <Card className="mb-6 p-4 text-sm text-amber-800">
          Can&apos;t reach the backend at <code className="font-mono">{process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}</code>.
          Start it with <code className="font-mono">uvicorn reportlens.server:app --port 8000</code>.
        </Card>
      )}

      {/* Source / upload */}
      <Card className="mb-6 p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-700">Your document</h2>
          {docs && (
            <span className="text-xs text-slate-400">
              source: <span className="font-medium text-slate-600">{docs.source}</span>
            </span>
          )}
        </div>
        <Uploader onIngested={refresh} />
        {docs && Object.keys(docs.documents).length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-100 pt-3">
            {Object.entries(docs.documents).map(([company, years]) => (
              <Badge key={company} tone="slate">
                {company}: {years.join(", ")}
              </Badge>
            ))}
          </div>
        )}
        <p className="mt-2 text-xs text-slate-400">
          No upload? It runs on a synthetic demo corpus (or a prebuilt index) so you can try it immediately.
        </p>
      </Card>

      {/* Tabs */}
      <Card className="p-5">
        <div className="mb-5 inline-flex rounded-xl bg-slate-100 p-1 text-sm font-medium">
          {(["search", "ask"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`rounded-lg px-4 py-1.5 transition ${
                tab === t ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-700"
              }`}
            >
              {t === "search" ? "🔍 Search" : "💬 Ask (agent)"}
            </button>
          ))}
        </div>
        {tab === "search" ? <SearchView /> : <AskView llmReady={!!health?.llm} documents={docs?.documents} />}
      </Card>

      <footer className="mt-10 text-center text-xs text-slate-400">
        ReportLens · hybrid RAG with a deterministic verifier ·{" "}
        <a className="underline hover:text-slate-600" href="https://github.com/sarf14/reportlens" target="_blank" rel="noreferrer">
          github.com/sarf14/reportlens
        </a>
      </footer>
    </main>
  );
}
