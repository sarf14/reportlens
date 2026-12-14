---
title: ReportLens
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
license: mit
short_description: Cited, verified answers from companies' annual reports (RAG)
---

# ReportLens — live demo

Agentic RAG over companies' annual reports: answers cited to the exact page, with a
deterministic verifier that checks every number against a cited source or a calculation.

This Space runs on a small **synthetic corpus** (4 companies × 3 years) so it needs no
setup and no copyrighted PDFs.

- **🔍 Search tab** — the live hybrid retriever (BM25 + dense + optional cross-encoder
  reranker). Ranked chunks with page citations and fusion scores. Works with no API key.
- **💬 Ask tab** — the full agent (research → tools → answer → verify). Enabled when an
  `LLM_API_KEY` is set as a Space **secret** (any OpenAI-compatible endpoint: Groq, Gemini,
  DeepSeek, OpenAI). Add `LLM_BASE_URL` and `LLM_MODEL` as secrets too.

Code, tests, and the retrieval ablation: https://github.com/sarf14/reportlens
