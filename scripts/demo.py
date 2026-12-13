"""Zero-setup, offline demo of the ReportLens pipeline - no API key, no downloads
(with --embedder hashing:512), no real PDFs.

    python scripts/demo.py                          # uses EMBEDDER from env (BGE if set)
    python scripts/demo.py --embedder hashing:512   # instant, no model download

It generates a handful of synthetic annual-report PDFs, runs the real ingest
pipeline (pdfplumber table extraction -> metadata-aware chunking), builds the
hybrid index, and then demonstrates the three things that make ReportLens more
than a vector-search wrapper:

  1. table-aware retrieval - figures come back from table chunks, with a page citation
  2. the safe calculator    - derived numbers are computed, never guessed
  3. the deterministic verifier - a claim with an unsourced number is caught

The LLM/agent narration is the only part that needs a key; run `python -m
reportlens.cli "..."` with LLM_API_KEY set for the full cited answer.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from evals.corpus import COMPANIES, YEARS, _fin, _fmt  # noqa: E402
from reportlens.ingest.chunk import chunk_blocks  # noqa: E402
from reportlens.ingest.pdf import extract_pdf  # noqa: E402
from reportlens.retrieval.embed import make_embedder  # noqa: E402
from reportlens.retrieval.index import CrossEncoderReranker, HybridIndex  # noqa: E402
from reportlens.schemas import Answer, Chunk, Claim, DocMeta  # noqa: E402
from reportlens.tools.calculator import calculate  # noqa: E402
from reportlens.verify import verify_answer  # noqa: E402

RULE = "-" * 72


def _make_pdf(path: Path, spec, year_idx: int) -> None:
    fy = YEARS[year_idx]
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    fin = _fin(spec, year_idx)
    table_rows = [["Particulars", fy]] + [[k, _fmt(v)] for k, v in fin.items()]
    t = Table(table_rows)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    doc.build([
        Paragraph(f"{spec.company} Annual Report {fy}", styles["Title"]),
        Paragraph("CHAIRMAN'S MESSAGE", styles["Heading2"]),
        Paragraph(f"Dear shareholders, {fy} was a year of {spec.growth_story} for {spec.company}.", styles["BodyText"]),
        PageBreak(),
        Paragraph("FINANCIAL HIGHLIGHTS", styles["Heading2"]),
        Paragraph("All figures in Rs crore unless stated otherwise.", styles["BodyText"]),
        Spacer(1, 12), t, PageBreak(),
        Paragraph("MANAGEMENT DISCUSSION AND ANALYSIS", styles["Heading2"]),
        Paragraph(spec.margin_story, styles["BodyText"]),
        PageBreak(),
        Paragraph("RISK FACTORS", styles["Heading2"]),
        Paragraph(spec.risk_story, styles["BodyText"]),
    ])


def _build_index(raw: Path, embedder_spec: str) -> HybridIndex:
    chunks: list[Chunk] = []
    tables = 0
    for spec in COMPANIES:
        for yi, fy in enumerate(YEARS):
            fname = f"{spec.company.replace(' ', '_')}_{fy}.pdf"
            _make_pdf(raw / fname, spec, yi)
            meta = DocMeta(file=fname, company=spec.company, fiscal_year=fy)
            doc_chunks = chunk_blocks(extract_pdf(raw / fname), meta)
            tables += sum(1 for c in doc_chunks if c.kind == "table")
            chunks += doc_chunks
    print(f"Ingested {len(COMPANIES) * len(YEARS)} PDFs -> {len(chunks)} chunks ({tables} tables)")
    embedder = make_embedder(embedder_spec, "", "")
    return HybridIndex(chunks, embedder)


def _show_search(index: HybridIndex, reranker, query: str, **kw) -> None:
    print(f"\nQ: {query}")
    hits = index.search(query, k=3, reranker=reranker, **kw)
    for h in hits:
        snippet = h.chunk.text.replace("\n", " ")[:90]
        print(f"   [{h.chunk.kind:5s}] {h.chunk.cite():42s} {snippet}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="local:BAAI/bge-small-en-v1.5",
                    help="e.g. 'hashing:512' for an instant run with no model download")
    ap.add_argument("--reranker", default="", help="cross-encoder model, e.g. BAAI/bge-reranker-base")
    args = ap.parse_args()

    print(RULE + "\nReportLens offline demo\n" + RULE)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        index = _build_index(raw, args.embedder)
    reranker = CrossEncoderReranker(args.reranker) if args.reranker else None

    print("\n" + RULE + "\n1. Table-aware retrieval (figures come from tables, with page citations)\n" + RULE)
    _show_search(index, reranker, "Acme Motors total borrowings FY2025", company="Acme", fiscal_year="FY2025")
    _show_search(index, reranker, "why did Helios Pharma become more profitable", company="Helios")
    _show_search(index, reranker, "what are the main risks for Orbit Telecom", company="Orbit")

    acme = next(s for s in COMPANIES if s.company == "Acme Motors")
    borrow_fy23, borrow_fy25 = _fmt(_fin(acme, 0)["Total borrowings"]), _fmt(_fin(acme, 2)["Total borrowings"])

    print("\n" + RULE + "\n2. Safe calculator (derived numbers are computed, never guessed)\n" + RULE)
    for expr in [f"({borrow_fy25}-{borrow_fy23})/{borrow_fy23}*100", "__import__('os').system('rm -rf /')"]:
        print(f"   calculate({expr!r}) -> {calculate(expr)}")

    print("\n" + RULE + "\n3. Deterministic verifier (an unsourced number is caught)\n" + RULE)
    table = next(c for c in index.chunks if c.company == "Acme Motors"
                 and c.fiscal_year == "FY2025" and c.kind == "table")
    seen = {table.chunk_id: table}
    good = Claim(text=f"Acme Motors total borrowings were Rs {borrow_fy25} crore in FY2025.", citations=[table.chunk_id])
    bad = Claim(text="Acme Motors plans to cut borrowings to Rs 500 crore next year.", citations=[table.chunk_id])
    ans = verify_answer(Answer(answer="demo", claims=[good, bad], confidence="high"), seen, calc_results=[])
    for cl in ans.claims:
        flagged = next((u for u in ans.unsupported_claims if u.startswith(cl.text)), None)
        print(f"   {'FLAGGED ' if flagged else 'ok      '}{cl.text}")
        if flagged:
            print(f"            -> {flagged[len(cl.text):].strip()}")
    print(f"\n   confidence downgraded high -> {ans.confidence} because a claim was unsupported")
    print("\n" + RULE + "\nFor the full agentic cited answer, set LLM_API_KEY and run:")
    print('   python -m reportlens.cli "How did Acme Motors borrowings change from FY2023 to FY2025?"')
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
