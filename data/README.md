# Data

Real annual-report PDFs are **not** committed to this repo — they are large and
copyrighted. They live only in your local `data/raw/` and are gitignored. The repo
ships a synthetic corpus ([`evals/corpus.py`](../evals/corpus.py)) so the demo and
the retrieval ablation run with no downloads at all; this directory is only for
running the agent over *real* company reports.

## Adding real reports

1. **Download the PDFs.** Get annual reports from each company's investor-relations
   page or from BSE/NSE filings. Save them into `data/raw/`.

2. **Name them however you like** and record the mapping in `data/manifest.csv`
   (one row per PDF). Copy the template and edit it:

   ```bash
   cp data/manifest.example.csv data/manifest.csv
   ```

   Columns:

   | column | meaning | example |
   |---|---|---|
   | `file` | filename inside `data/raw/` | `infosys_fy2025.pdf` |
   | `company` | display name, used in citations | `Infosys` |
   | `fiscal_year` | `FY` + 4-digit year | `FY2025` |
   | `doc_type` | `annual_report`, `earnings_call`, or `other` | `annual_report` |

3. **Add your LLM key.** Copy `.env.example` to `.env` and set `LLM_API_KEY`
   (DeepSeek, OpenAI, or any OpenAI-compatible endpoint). The embedder and reranker
   are local and need no key.

4. **Build the index and ask:**

   ```bash
   python -m reportlens.ingest.build_index
   python -m reportlens.cli "How did Tata Motors' total borrowings change from FY2023 to FY2025?"
   ```

## Layout

```
data/
  raw/              your PDFs (gitignored)
  manifest.csv      your file -> company/year mapping (gitignored)
  manifest.example.csv   template (committed)
  index/            built index: vectors.npy + chunks.jsonl (gitignored)
```
