# ReportLens

[![Live demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://sarf14-reportlens-app-xknetz.streamlit.app/)
[![CI](https://github.com/sarf14/reportlens/actions/workflows/ci.yml/badge.svg)](https://github.com/sarf14/reportlens/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Ask questions about Indian listed companies and get answers cited to the exact page of their annual reports.**

**🚀 Live demo:** https://sarf14-reportlens-app-xknetz.streamlit.app/ — the Search tab (hybrid retrieval with page citations) runs on a synthetic corpus, no key needed.

> *"How did Tata Motors' total borrowings change from FY2023 to FY2025, and what did management say about it?"*
>
> Tata Motors cut total borrowings from Rs X crore to Rs Y crore (−Z%) … [1] [2]
> `[1] Tata Motors FY2023 annual report, p.212 · [2] Tata Motors FY2025 annual report, p.198`

ReportLens is an agentic RAG system. A LangGraph agent splits the question into per-company,
per-year searches, retrieves from a hybrid index built from the reports (tables parsed separately as markdown), does every calculation with a calculator tool rather than in its head, and writes a structured, cited answer. A deterministic verifier then checks that every number in the answer appears in a cited page or a calculation, and sends the answer back for revision if it does not.

### A real example (actual Infosys annual reports)

Run locally over Infosys' real FY2024 and FY2025 filings:

```text
$ python -m reportlens.cli "How did Infosys' revenue from operations change from FY2024 to FY2025 in percent?"

Infosys' revenue from operations rose from ₹153,670 crore in FY2024 to ₹162,990 crore in
FY2025, an increase of ~6.06%.
  [1] FY2024: ₹153,670 crore   (Infosys FY2024 annual report, p.273)
  [2] FY2025: ₹162,990 crore   (Infosys FY2025 annual report, p.277)
  calc: (162990-153670)/153670*100 = 6.064944
  confidence: high
```

Both figures match Infosys' filings and the page citations are real; every number was verified
against a cited source or the calculator before the answer was returned. Annual-report PDFs are
copyrighted, so they are not included in this repo — the public demo runs on a synthetic corpus,
but the pipeline is identical.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        PDF[Annual report PDFs] --> P[pdfplumber<br/>tables → markdown<br/>prose without tables]
        P --> C[Chunker<br/>company · FY · page · section]
        C --> E[BGE embeddings → FAISS]
        C --> B[BM25 keyword index]
    end
    subgraph Agent[LangGraph agent]
        Q[Question] --> R[research LLM]
        R -- tool calls --> T{tools}
        T -- search_reports --> H[Hybrid search<br/>RRF fusion + cross-encoder rerank]
        T -- calculate --> K[Safe AST calculator]
        T -- list_documents --> D[Catalog]
        H --> R
        K --> R
        R -- done --> A[answer: JSON with claims + chunk citations]
        A --> V[verify: citations retrieved?<br/>every number in source or calc?]
        V -- unsupported, 1 retry --> A
    end
    E --> H
    B --> H
    V --> OUT[Cited answer + sources + trace]
```

## Why these design choices

| Problem in financial RAG | What ReportLens does |
|---|---|
| Key numbers live in tables that plain text extraction scrambles | Tables extracted with pdfplumber and kept whole as markdown chunks; prose indexed without table regions so figures are not duplicated |
| Dense embeddings blur exact tokens like "EBITDA" or "FY2024" | Hybrid retrieval: BM25 + dense vectors, merged with reciprocal rank fusion, then a cross-encoder reranker |
| Chunks often never mention the company name | Company, year and section are prefixed to every chunk before indexing; metadata filters per search |
| LLMs get 4–5 digit arithmetic wrong | Every derived figure must come from the `calculate` tool (AST-based, no `eval`) |
| Hallucinated figures and citations | Structured output (Pydantic) plus a deterministic verifier; unsupported claims trigger a revision and are reported |
| "Works on my demo" | Eval harness over a golden question set: numeric accuracy, citation hit rate, faithfulness, abstention |

## Try it in 30 seconds (no API key, no downloads)

```bash
pip install -e ".[dev]"
python scripts/demo.py --embedder hashing:512
```

This generates synthetic annual-report PDFs, runs the real ingest pipeline (table
extraction → chunking → hybrid index), and demonstrates table-aware retrieval with
page citations, the safe calculator, and the deterministic verifier catching an
unsourced number — the whole system end to end except the LLM narration.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[local,ui,dev]"
cp .env.example .env          # add your LLM_API_KEY (DeepSeek, OpenAI, or any OpenAI-compatible API)
set -a && source .env && set +a
```

**1. Add reports.** Download annual-report PDFs from each company's investor-relations page (or BSE/NSE filings) into `data/raw/`, then list them:

```bash
cp data/manifest.example.csv data/manifest.csv   # one row per PDF: file,company,fiscal_year,doc_type
```

See [`data/README.md`](data/README.md) for the full data setup (PDFs stay local and gitignored; only the manifest template is committed).

**2. Build the index**

```bash
python -m reportlens.ingest.build_index
```

**3. Ask**

```bash
python -m reportlens.cli "Compare Infosys and TCS operating margins in FY2025"
uvicorn reportlens.api:app --reload        # POST /ask  {"question": "...", "include_trace": true}
streamlit run app.py                       # web UI: Search explorer (no key) + agent Ask tab
```

The Streamlit app has a **Search** tab (the live hybrid retriever — ranked chunks
with page citations, fusion scores and which retriever found each one; works with
no API key against the built-in demo corpus), an **Ask** tab that runs the full
agent once `LLM_API_KEY` is set, and an **Upload** tab to ingest your own PDF at runtime.

### Custom web UI (React / Next.js)

A bespoke frontend lives in [`frontend/`](frontend/) and talks to a fuller JSON API
([`reportlens/server.py`](reportlens/server.py): `/search`, `/ask`, `/upload`, `/documents`, with CORS):

```bash
uvicorn reportlens.server:app --port 8000     # backend (loads the demo corpus by default)
cd frontend && npm install && npm run dev      # http://localhost:3000
```

Hero with metric badges, a drag-and-drop PDF uploader, a Search view with result cards, and an
Ask view rendering the agent's claims, citations, calculator math, confidence and trace. The
frontend deploys free to Vercel; the heavy Python backend runs separately (see `frontend/README.md`).

**Docker**: build the index first, then `docker build -t reportlens . && docker run -p 8000:8000 --env-file .env reportlens`.

## Evaluation

### Retrieval ablation (offline, reproducible)

The question that justifies the whole retrieval design — *is hybrid + reranking
actually worth it over plain vector search?* — is answered with a self-contained,
deterministic benchmark. [`evals/corpus.py`](evals/corpus.py) builds a labeled
synthetic corpus (4 companies × 3 years, 48 chunks) with a query set where every
query has exactly one correct chunk. Half the queries use source tokens (favouring
BM25); half are paraphrases whose words never appear in the target (favouring dense
embeddings). [`evals/retrieval_eval.py`](evals/retrieval_eval.py) scores each stage
against ground truth — no LLM, no network after the one-time model download.

```bash
python evals/retrieval_eval.py                      # real BGE embeddings + cross-encoder reranker
EMBEDDER=hashing:512 python evals/retrieval_eval.py  # instant smoke run, no download
```

**Results** (48 queries over 48 chunks; `bge-small-en-v1.5` embeddings, `bge-reranker-base`):

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| bm25 | 0.458 | 0.625 | 0.625 | 0.538 | 0.561 |
| dense | 0.646 | 0.812 | 0.812 | 0.715 | 0.740 |
| hybrid | 0.521 | 0.688 | 0.833 | 0.613 | 0.667 |
| **hybrid + rerank** | 0.479 | **0.854** | **0.958** | 0.687 | **0.756** |

Recall@5 on the paraphrased ("semantic") queries, which is where retrieval quality
really shows:

| | bm25 | dense | hybrid | hybrid + rerank |
|---|---|---|---|---|
| Semantic Recall@5 | 0.250 | 0.625 | 0.667 | **0.917** |

Each stage earns its place: BM25 alone gets every exact-token lookup but only a
quarter of the paraphrases; dense embeddings close most of that gap; hybrid fusion
lifts Recall@5 further; and the cross-encoder reranker takes semantic Recall@5 from
0.67 to **0.92** and posts the best nDCG@5 overall. (Dense alone keeps a slight edge
on Recall@1/MRR — the reranker optimises the top-5 ordering, not just the first hit.)

> Building this ablation immediately caught a real bug: the reranker was scoring raw
> chunk text without the company/year prefix the other retrievers use, so it couldn't
> tell near-identical table chunks apart. Fixing it moved semantic Recall@5 from 0.33
> to 0.92 — which is the point of having an eval.

The breakdown by query kind shows *why*: BM25 nails exact-token lookups but misses
paraphrases; dense embeddings do the opposite; hybrid fusion keeps both strengths,
and the cross-encoder reranker sharpens the top-ranked result (MRR / nDCG).

### End-to-end agent eval (needs an LLM)

```bash
cp evals/golden.example.jsonl evals/golden.jsonl   # write ~50 questions with answers you checked by hand
python evals/run_evals.py evals/golden.jsonl
```

Question types: single lookups, multi-year changes, cross-company comparisons, qualitative "why" questions, and unanswerable questions (the agent should say the reports do not contain the answer).

| Metric | Meaning |
|---|---|
| Numeric accuracy | Share of expected figures present in the answer (1% relative tolerance) |
| Citation hit rate | Answer cites a page that actually contains the evidence |
| Faithfulness | 1 − unsupported claims ÷ claims, from the verifier |
| Abstention | Unanswerable questions correctly declined |

## Tests

```bash
pytest -q     # 11 tests: table extraction, hybrid search + filters, calculator safety, agent loop with a scripted LLM, verifier retry, eval scoring
```

Tests build synthetic annual-report PDFs with reportlab and use a hashing embedder, so they run offline in about a second. CI runs them on Python 3.10–3.12 plus an offline smoke run of the retrieval ablation.

## Project layout

```
reportlens/
  ingest/      pdf.py (tables + prose), chunk.py, build_index.py
  retrieval/   embed.py (BGE / OpenAI / hashing), index.py (FAISS + BM25 + RRF + rerank)
  tools/       calculator.py
  agent.py     LangGraph graph: research → tools → answer → verify
  verify.py    citation and number checks
  api.py, server.py (full JSON API for the web UI), cli.py, factory.py, config.py, schemas.py
app.py         Streamlit UI (Search + Ask + Upload)
frontend/      Next.js + TypeScript + Tailwind custom web UI
scripts/       demo.py (zero-setup offline walkthrough)
evals/         corpus.py (labeled synthetic corpus), retrieval_eval.py (ablation), run_evals.py (end-to-end)
tests/
```

## Roadmap

- [x] Offline, reproducible retrieval ablation (BM25 vs dense vs hybrid vs + reranker) on a labeled synthetic corpus
- [x] Streamlit UI with a retrieval explorer and an agent Ask tab
- [ ] Golden set of 50 questions over 3 companies × 3 years, with published end-to-end eval results
- [ ] Clickable citations that open the PDF at the cited page
- [ ] Expose `search_reports` as an MCP server so Claude or Cursor can query the reports
- [ ] Earnings-call transcripts and quarter-level questions
