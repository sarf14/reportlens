"""Build the search index from data/manifest.csv.

    python -m reportlens.ingest.build_index            # uses EMBEDDER from env
    EMBEDDER=hashing:512 python -m reportlens.ingest.build_index   # offline smoke run
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

from reportlens.config import get_settings
from reportlens.ingest.chunk import chunk_blocks
from reportlens.ingest.pdf import extract_pdf
from reportlens.retrieval.embed import make_embedder
from reportlens.retrieval.index import HybridIndex
from reportlens.schemas import DocMeta


def read_manifest(path: Path) -> list[DocMeta]:
    with path.open(newline="") as f:
        return [DocMeta(**{k: v.strip() for k, v in row.items() if v}) for row in csv.DictReader(f)]


def main() -> int:
    s = get_settings()
    data = Path(s.data_dir)
    manifest = data / "manifest.csv"
    if not manifest.exists():
        print(f"Missing {manifest}. Copy data/manifest.example.csv and list your PDFs.", file=sys.stderr)
        return 1
    chunks = []
    for meta in read_manifest(manifest):
        pdf = data / "raw" / meta.file
        if not pdf.exists():
            print(f"skip (not found): {pdf}", file=sys.stderr)
            continue
        t0 = time.time()
        blocks = extract_pdf(pdf)
        doc_chunks = chunk_blocks(blocks, meta)
        tables = sum(1 for c in doc_chunks if c.kind == "table")
        print(f"{meta.company} {meta.fiscal_year}: {len(doc_chunks)} chunks ({tables} tables) in {time.time() - t0:.1f}s")
        chunks += doc_chunks
    if not chunks:
        print("No chunks built.", file=sys.stderr)
        return 1
    embedder = make_embedder(s.embedder, s.embed_base_url, s.embed_api_key)
    t0 = time.time()
    HybridIndex(chunks, embedder).save(s.index_dir)
    print(f"Indexed {len(chunks)} chunks into {s.index_dir} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
