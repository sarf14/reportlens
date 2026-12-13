# ReportLens

**Ask questions about Indian listed companies and get answers cited to the exact page of their annual reports.**

> *"How did Tata Motors' total borrowings change from FY2023 to FY2025, and what did management say about it?"*
>
> Tata Motors cut total borrowings from Rs X crore to Rs Y crore (−Z%) … [1] [2]
> `[1] Tata Motors FY2023 annual report, p.212 · [2] Tata Motors FY2025 annual report, p.198`

ReportLens is an agentic RAG system. A LangGraph agent splits the question into per-company,
per-year searches, retrieves from a hybrid index built from the reports (tables parsed separately as markdown), does every calculation with a calculator tool rather than in its head, and writes a structured, cited answer. A deterministic verifier then checks that every number in the answer appears in a cited page or a calculation, and sends the answer back for revision if it does not.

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

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[local,dev]"
cp .env.example .env          # add your LLM_API_KEY (DeepSeek, OpenAI, or any OpenAI-compatible API)
set -a && source .env && set +a
```

**1. Add reports.** Download annual-report PDFs from each company's investor-relations page (or BSE/NSE filings) into `data/raw/`, then list them:

```bash
cp data/manifest.example.csv data/manifest.csv   # one row per PDF: file,company,fiscal_year,doc_type
```

**2. Build the index**

```bash
python -m reportlens.ingest.build_index
```

**3. Ask**

```bash
python -m reportlens.cli "Compare Infosys and TCS operating margins in FY2025"
uvicorn reportlens.api:app --reload        # POST /ask  {"question": "...", "include_trace": true}
```

**Docker**: build the index first, then `docker build -t reportlens . && docker run -p 8000:8000 --env-file .env reportlens`.

## Evaluation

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

**Results:** _to be filled after the first eval run (dataset, model, numbers, and an ablation: dense-only vs hybrid vs hybrid + reranker)._

## Tests

```bash
pytest -q     # 11 tests: table extraction, hybrid search + filters, calculator safety, agent loop with a scripted LLM, verifier retry, eval scoring
```

Tests build synthetic annual-report PDFs with reportlab and use a hashing embedder, so they run offline in about a second.

## Project layout

```
reportlens/
  ingest/      pdf.py (tables + prose), chunk.py, build_index.py
  retrieval/   embed.py (BGE / OpenAI / hashing), index.py (FAISS + BM25 + RRF + rerank)
  tools/       calculator.py
  agent.py     LangGraph graph: research → tools → answer → verify
  verify.py    citation and number checks
  api.py, cli.py, factory.py, config.py, schemas.py
evals/         run_evals.py, golden.example.jsonl
tests/
```

## Roadmap

- [ ] Golden set of 50 questions over 3 companies × 3 years, with published eval results and ablations
- [ ] Streamlit UI with clickable citations that open the PDF page
- [ ] Expose `search_reports` as an MCP server so Claude or Cursor can query the reports
- [ ] Earnings-call transcripts and quarter-level questions
