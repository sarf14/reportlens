"""Offline retrieval ablation: how much does each retrieval stage actually help?

    python evals/retrieval_eval.py                       # real BGE embeddings (needs .[local])
    EMBEDDER=hashing:512 python evals/retrieval_eval.py   # instant smoke run, no downloads

Runs the labeled query set in evals/corpus.py against four configurations and
scores each against ground truth:

    bm25            keyword only (rank-bm25)
    dense           semantic vectors only (FAISS)
    hybrid          dense + bm25 fused with reciprocal rank fusion
    hybrid+rerank   hybrid, then a cross-encoder reranker (skipped if unavailable)

No LLM and no network (after the one-time embedding-model download). Every query
has exactly one correct chunk among the whole corpus, so the retriever has to
discriminate across all companies and years - filters are deliberately not used.

Metrics (averaged over queries): Recall@1/@3/@5, MRR, nDCG@5. Results are also
broken down by query kind - "exact" (source tokens, favours BM25) vs "semantic"
(paraphrases, favours dense) - to show why hybrid wins overall.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.corpus import build_chunks, build_queries  # noqa: E402
from reportlens.retrieval.embed import make_embedder  # noqa: E402
from reportlens.retrieval.index import CrossEncoderReranker, HybridIndex  # noqa: E402

KS = (1, 3, 5)


def _rank_of_relevant(ranked_ids: list[str], relevant: set[str]) -> int | None:
    for r, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            return r
    return None


def _score_query(ranked_ids: list[str], relevant: set[str]) -> dict[str, float]:
    rank = _rank_of_relevant(ranked_ids, relevant)
    out = {f"recall@{k}": float(bool(rank and rank <= k)) for k in KS}
    out["mrr"] = 1.0 / rank if rank else 0.0
    out["ndcg@5"] = 1.0 / math.log2(rank + 1) if rank and rank <= 5 else 0.0
    return out


def _aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = [f"recall@{k}" for k in KS] + ["mrr", "ndcg@5"]
    return {k: round(mean(r[k] for r in rows), 3) for k in keys}


def evaluate(index: HybridIndex, reranker: CrossEncoderReranker | None) -> dict:
    queries = build_queries()
    configs: list[tuple[str, dict]] = [
        ("bm25", {"mode": "bm25"}),
        ("dense", {"mode": "dense"}),
        ("hybrid", {"mode": "hybrid"}),
    ]
    if reranker is not None:
        configs.append(("hybrid+rerank", {"mode": "hybrid", "reranker": reranker}))

    results: dict[str, dict] = {}
    for name, kw in configs:
        per_query, by_kind = [], {"exact": [], "semantic": []}
        for q in queries:
            hits = index.search(q.query, k=5, **kw)
            s = _score_query([h.chunk.chunk_id for h in hits], set(q.relevant))
            per_query.append(s)
            by_kind[q.kind].append(s)
        results[name] = {
            "overall": _aggregate(per_query),
            "exact": _aggregate(by_kind["exact"]),
            "semantic": _aggregate(by_kind["semantic"]),
        }
    return {"n_queries": len(queries), "n_chunks": len(index.chunks), "configs": results}


def _table(results: dict) -> str:
    cols = [f"Recall@{k}" for k in KS] + ["MRR", "nDCG@5"]
    keys = [f"recall@{k}" for k in KS] + ["mrr", "ndcg@5"]
    lines = ["| Configuration | " + " | ".join(cols) + " |",
             "|---|" + "|".join(["---"] * len(cols)) + "|"]
    for name, r in results["configs"].items():
        o = r["overall"]
        lines.append(f"| {name} | " + " | ".join(f"{o[k]:.3f}" for k in keys) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=os.environ.get("EMBEDDER", "local:BAAI/bge-small-en-v1.5"))
    ap.add_argument("--reranker", default=os.environ.get("RERANKER", "BAAI/bge-reranker-base"))
    ap.add_argument("--out", default="evals/retrieval_results.json")
    args = ap.parse_args()

    t0 = time.time()
    embedder = make_embedder(args.embedder, os.environ.get("EMBED_BASE_URL", ""), os.environ.get("EMBED_API_KEY", ""))
    index = HybridIndex(build_chunks(), embedder)
    reranker = None
    if args.reranker:
        try:
            reranker = CrossEncoderReranker(args.reranker)
        except Exception as err:  # sentence-transformers missing or model unavailable
            print(f"(reranker disabled: {err})", file=sys.stderr)

    results = evaluate(index, reranker)
    results["embedder"] = args.embedder
    results["reranker"] = args.reranker if reranker else None
    results["elapsed_s"] = round(time.time() - t0, 1)

    table = _table(results)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nEmbedder: {results['embedder']}   Reranker: {results['reranker']}")
    print(f"{results['n_queries']} queries over {results['n_chunks']} chunks, {results['elapsed_s']}s\n")
    print(table)
    print("\nBy query kind (Recall@5):")
    for name, r in results["configs"].items():
        print(f"  {name:16s} exact {r['exact']['recall@5']:.3f}   semantic {r['semantic']['recall@5']:.3f}")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
