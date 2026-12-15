"use client";

import { useRef, useState } from "react";
import { api } from "@/lib/api";
import { Spinner } from "./ui";

export function Uploader({ onIngested }: { onIngested: () => void }) {
  const [files, setFiles] = useState<File[]>([]);
  const [company, setCompany] = useState("");
  const [fy, setFy] = useState("");
  const [loading, setLoading] = useState(false);
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  async function ingest() {
    if (!files.length) return;
    setLoading(true);
    setError("");
    setMsg("");
    try {
      const res = await api.upload(files, company, fy);
      setMsg(`Ingested ${files.length} file(s) → ${res.chunks} chunks (${res.tables} tables).`);
      onIngested();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          setFiles(Array.from(e.dataTransfer.files).filter((f) => f.type === "application/pdf"));
        }}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-xl border-2 border-dashed px-4 py-6 text-center text-sm transition ${
          drag ? "border-indigo-400 bg-indigo-50" : "border-slate-300 bg-slate-50/60 hover:border-slate-400"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf"
          multiple
          hidden
          onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
        />
        {files.length ? (
          <span className="font-medium text-slate-700">{files.map((f) => f.name).join(", ")}</span>
        ) : (
          <span className="text-slate-500">Drop an annual-report PDF here, or click to choose</span>
        )}
      </div>

      <div className="flex flex-col gap-2 sm:flex-row">
        <input
          value={company}
          onChange={(e) => setCompany(e.target.value)}
          placeholder="Company (optional)"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-400"
        />
        <input
          value={fy}
          onChange={(e) => setFy(e.target.value)}
          placeholder="Fiscal year (optional)"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-400"
        />
        <button
          onClick={ingest}
          disabled={loading || !files.length}
          className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-700 disabled:opacity-40"
        >
          {loading ? "Ingesting…" : "Ingest"}
        </button>
      </div>

      {loading && <Spinner label="Parsing tables & embedding (large reports take a while)…" />}
      {msg && <p className="text-sm text-emerald-700">{msg}</p>}
      {error && <p className="text-sm text-rose-700">{error}</p>}
      <p className="text-xs text-slate-400">Ingested at runtime and discarded — nothing is stored.</p>
    </div>
  );
}
