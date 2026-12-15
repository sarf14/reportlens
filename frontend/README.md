# ReportLens — web frontend

A Next.js (App Router, TypeScript, Tailwind) UI for ReportLens. It calls the FastAPI
backend ([`reportlens/server.py`](../reportlens/server.py)) for search, the agent, and PDF upload.

## Run locally (two terminals)

**1. Backend** (from the repo root, with your `.env` loaded):

```bash
uvicorn reportlens.server:app --port 8000
```

**2. Frontend:**

```bash
cd frontend
npm install
npm run dev            # http://localhost:3000
```

The frontend reads the backend URL from `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).
Copy `.env.example` to `.env.local` to override.

## What's here

- `app/page.tsx` — hero, document/upload bar, and the Search / Ask tabs
- `components/SearchView.tsx` — live hybrid retrieval: ranked result cards with page citations,
  fusion scores, and which retriever (dense / bm25) found each one
- `components/AskView.tsx` — the agent's answer with claims + citations, the calculator's math,
  a confidence pill, verifier flags, and a collapsible trace
- `components/Uploader.tsx` — drag-and-drop PDF upload (ingested at runtime, nothing stored)
- `lib/api.ts` — typed client for the backend

## Deploy (Vercel)

Import the repo on Vercel, set **Root Directory** to `frontend`, and set `NEXT_PUBLIC_API_URL`
to your backend's public URL. The frontend is static-friendly and deploys free; the heavy
Python backend (torch + FAISS) runs separately (locally for demos, or any container host).
