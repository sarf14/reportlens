"""HTTP API.   uvicorn reportlens.api:app --reload"""
from __future__ import annotations

import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from reportlens.agent import ask
from reportlens.factory import make_agent

app = FastAPI(title="ReportLens", description="Cited answers from Indian companies' annual reports.")


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    include_trace: bool = False


@lru_cache(maxsize=1)
def _agent():
    return make_agent()


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/documents")
def documents() -> dict:
    _, index = _agent()
    return index.companies()


@app.post("/ask")
def ask_endpoint(q: Question) -> dict:
    agent, _ = _agent()
    t0 = time.time()
    try:
        out = ask(agent, q.question)
    except Exception as err:  # surface provider errors clearly
        raise HTTPException(status_code=502, detail=f"Agent failed: {err}") from err
    out["latency_s"] = round(time.time() - t0, 2)
    if not q.include_trace:
        out.pop("trace", None)
    return out
