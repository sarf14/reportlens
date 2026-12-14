"""Hybrid index: dense vectors (FAISS, inner product on normalized embeddings) plus BM25 keywords,
merged with reciprocal rank fusion, then optionally reranked by a cross-encoder.

Why hybrid: financial questions mix semantics ("how did profitability change") with exact tokens
that dense models blur ("EBITDA", "FY2024", "Rs 3,412 crore"). BM25 catches the tokens, dense
retrieval catches the meaning, and RRF combines them without tuning score scales.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from reportlens.retrieval.embed import Embedder
from reportlens.schemas import Chunk, Hit

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower().replace(",", ""))


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder
        vecs = vectors if vectors is not None else embedder.embed_docs([self._doc_text(c) for c in chunks])
        self.vectors = vecs.astype("float32")
        self.faiss = faiss.IndexFlatIP(self.vectors.shape[1])
        self.faiss.add(self.vectors)
        self.bm25 = BM25Okapi([tokenize(self._doc_text(c)) for c in chunks])

    @staticmethod
    def _doc_text(c: Chunk) -> str:
        # Prefix metadata so "Infosys FY2024 revenue" can match chunks that never repeat the company name.
        return f"{c.company} {c.fiscal_year} {c.section}\n{c.text}"

    # --- persistence -------------------------------------------------------------------------
    def save(self, index_dir: str | Path) -> None:
        d = Path(index_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        # utf-8 explicitly: report text is full of non-latin-1 characters (e.g. the rupee sign),
        # and Windows would otherwise default to cp1252 and fail to encode them.
        (d / "chunks.jsonl").write_text("\n".join(c.model_dump_json() for c in self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path, embedder: Embedder) -> "HybridIndex":
        d = Path(index_dir)
        chunks = [Chunk.model_validate_json(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(chunks, embedder, np.load(d / "vectors.npy"))

    # --- search ------------------------------------------------------------------------------
    def _allowed(self, company: str | None, fiscal_year: str | None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if company:
            mask &= np.array([company.lower() in c.company.lower() for c in self.chunks])
        if fiscal_year:
            fy = fiscal_year.upper().replace(" ", "")
            mask &= np.array([c.fiscal_year.upper() == fy for c in self.chunks])
        return mask

    def search(
        self,
        query: str,
        k: int = 8,
        company: str | None = None,
        fiscal_year: str | None = None,
        reranker: Reranker | None = None,
        pool: int = 40,
        rrf_k: int = 60,
        mode: str = "hybrid",
    ) -> list[Hit]:
        """mode: "hybrid" (dense + BM25 via RRF, the default), "dense" or "bm25".
        The single-retriever modes exist mainly for the retrieval ablation in evals/."""
        mask = self._allowed(company, fiscal_year)
        if not mask.any():
            return []
        n = len(self.chunks)

        qv = self.embedder.embed_query(query)[None, :].astype("float32")
        _, dense_ids = self.faiss.search(qv, min(n, max(pool * 4, pool)))
        dense_rank = [int(i) for i in dense_ids[0] if i >= 0 and mask[i]][:pool]

        bm = self.bm25.get_scores(tokenize(query))
        bm[~mask] = -np.inf
        bm_order = [int(i) for i in np.argsort(-bm) if np.isfinite(bm[i]) and bm[i] > 0][:pool]

        rankings = {"dense": dense_rank, "bm25": bm_order}
        use = {"dense": ["dense"], "bm25": ["bm25"]}.get(mode, ["dense", "bm25"])
        fused: dict[int, float] = {}
        sources: dict[int, list[str]] = {}
        for name in use:
            ranking = rankings[name]
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
                sources.setdefault(i, []).append(name)
        ranked = sorted(fused, key=fused.get, reverse=True)[:pool]

        if reranker and ranked:
            # Rerank the metadata-prefixed text (same as dense/BM25 see), so the cross-encoder
            # can tell otherwise near-identical table chunks apart by company and year.
            scores = reranker.score(query, [self._doc_text(self.chunks[i]) for i in ranked])
            order = sorted(zip(ranked, scores), key=lambda t: t[1], reverse=True)
            return [Hit(chunk=self.chunks[i], score=float(s), sources=sources[i]) for i, s in order[:k]]
        return [Hit(chunk=self.chunks[i], score=fused[i], sources=sources[i]) for i in ranked[:k]]

    def companies(self) -> dict[str, list[str]]:
        out: dict[str, set[str]] = {}
        for c in self.chunks:
            out.setdefault(c.company, set()).add(c.fiscal_year)
        return {k: sorted(v) for k, v in sorted(out.items())}
