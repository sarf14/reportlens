"""Full HTTP backend for the custom web frontend (frontend/).

    uvicorn reportlens.server:app --reload --port 8000

Serves the hybrid retriever and the agent over JSON, with CORS so a React/Next app can call
it. Loads the built-in synthetic corpus by default (so it runs with no setup and no key); point
it at a real index with INDEX_DIR, or upload PDFs at runtime via POST /upload.

Endpoints:
  GET  /health                      -> {"ok": true, "llm": bool}
  GET  /documents                   -> {company: [fiscal_year, ...]}
  POST /search  {query, company?, fiscal_year?, k?, rerank?}  -> {hits: [...]}
  POST /ask     {question}          -> {answer, sources, trace, latency_s}
  POST /upload  (multipart pdfs[], company?, fiscal_year?)     -> {chunks, tables, documents}
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from reportlens.config import get_settings
from reportlens.retrieval.embed import make_embedder
from reportlens.retrieval.index import CrossEncoderReranker, HybridIndex

app = FastAPI(title="ReportLens API", description="Cited, verified answers from annual reports.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

_S = get_settings()
_LOCK = Lock()
_STATE: dict = {"index": None, "reranker": None, "source": "demo corpus"}


def _embedder():
    return make_embedder(_S.embedder, _S.embed_base_url, _S.embed_api_key)


def _default_index() -> HybridIndex:
    if Path(_S.index_dir, "chunks.jsonl").exists():
        _STATE["source"] = f"index dir ({_S.index_dir})"
        return HybridIndex.load(_S.index_dir, _embedder())
    from evals.corpus import build_chunks

    _STATE["source"] = "demo corpus"
    return HybridIndex(build_chunks(), _embedder())


def _index() -> HybridIndex:
    with _LOCK:
        if _STATE["index"] is None:
            _STATE["index"] = _default_index()
        return _STATE["index"]


def _reranker() -> CrossEncoderReranker | None:
    if not _S.reranker:
        return None
    with _LOCK:
        if _STATE["reranker"] is None:
            try:
                _STATE["reranker"] = CrossEncoderReranker(_S.reranker)
            except Exception:
                _STATE["reranker"] = False  # tried and failed; don't retry
    return _STATE["reranker"] or None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=400)
    company: str | None = None
    fiscal_year: str | None = None
    k: int = Field(default=6, ge=1, le=10)
    rerank: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "llm": bool(_S.llm_api_key), "source": _STATE["source"]}


@app.get("/documents")
def documents() -> dict:
    return {"documents": _index().companies(), "source": _STATE["source"]}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    reranker = _reranker() if req.rerank else None
    hits = _index().search(req.query, k=req.k, company=req.company or None,
                           fiscal_year=req.fiscal_year or None, reranker=reranker)
    return {"hits": [
        {"chunk_id": h.chunk.chunk_id, "citation": h.chunk.cite(), "company": h.chunk.company,
         "fiscal_year": h.chunk.fiscal_year, "page": h.chunk.page, "kind": h.chunk.kind,
         "score": round(h.score, 4), "sources": h.sources, "text": h.chunk.text[:4000]}
        for h in hits
    ]}


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> dict:
    if not _S.llm_api_key:
        raise HTTPException(status_code=400, detail="LLM not configured. Set LLM_API_KEY to enable Ask.")
    from reportlens.agent import ask as run_ask
    from reportlens.agent import build_agent
    from reportlens.llm import OpenAICompatibleChat

    llm = OpenAICompatibleChat(_S.llm_base_url, _S.llm_api_key, _S.llm_model)
    agent = build_agent(llm, _index(), _reranker(), _S.max_tool_rounds)
    t0 = time.time()
    try:
        out = run_ask(agent, req.question)
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"Agent failed: {err}") from err
    out["latency_s"] = round(time.time() - t0, 2)
    return out


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...), company: str = Form(""), fiscal_year: str = Form("")) -> dict:
    from reportlens.ingest.chunk import chunk_blocks
    from reportlens.ingest.pdf import extract_pdf
    from reportlens.schemas import DocMeta

    chunks = []
    for f in files:
        data = await f.read()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            name = f.filename or "upload.pdf"
            co = company.strip() or Path(name).stem.replace("_", " ")
            meta = DocMeta(file=name, company=co, fiscal_year=fiscal_year.strip() or "FY—", doc_type="annual_report")
            chunks += chunk_blocks(extract_pdf(path), meta)
        finally:
            os.unlink(path)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text extracted — is this a text-based (not scanned) PDF?")
    with _LOCK:
        _STATE["index"] = HybridIndex(chunks, _embedder())
        _STATE["source"] = f"uploaded ({len(files)} file(s))"
    tables = sum(1 for c in chunks if c.kind == "table")
    return {"chunks": len(chunks), "tables": tables, "documents": _STATE["index"].companies()}


@app.post("/reset")
def reset() -> dict:
    with _LOCK:
        _STATE["index"] = None
    return {"ok": True}
