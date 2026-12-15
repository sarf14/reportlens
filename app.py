"""ReportLens Streamlit UI.

    pip install -e ".[ui]"
    streamlit run app.py

Three sources (sidebar):
  * Upload PDF(s)      - drop in an annual report; it is ingested at runtime (tables → markdown,
                         metadata-aware chunks, hybrid index) and queried live. Nothing is stored.
  * Built-in demo corpus - a synthetic corpus, so the app runs with zero setup.
  * Index directory    - a prebuilt index (python -m reportlens.ingest.build_index).

Two tabs:
  * Search - the hybrid retriever, live: ranked chunks with page citations, fusion scores
             and which retriever (dense / bm25) found each one. No API key needed.
  * Ask    - the full agent (research → tools → answer → verify) with claims, citations,
             calculations and confidence. Needs LLM_API_KEY (any OpenAI-compatible endpoint).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st

from reportlens.config import get_settings
from reportlens.retrieval.embed import make_embedder
from reportlens.retrieval.index import CrossEncoderReranker, HybridIndex

st.set_page_config(page_title="ReportLens", page_icon="📊", layout="wide")

# On Streamlit Community Cloud, LLM credentials are set as app secrets; surface them as env vars
# so config.get_settings() (which reads os.environ) picks them up and the Ask tab works.
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:
    pass


def _embedder(spec: str):
    return make_embedder(spec, os.environ.get("EMBED_BASE_URL", ""), os.environ.get("EMBED_API_KEY", ""))


@st.cache_resource(show_spinner="Loading index…")
def load_index(source: str, embedder_spec: str, index_dir: str) -> HybridIndex:
    if source == "Built-in demo corpus":
        from evals.corpus import build_chunks

        return HybridIndex(build_chunks(), _embedder(embedder_spec))
    return HybridIndex.load(index_dir, _embedder(embedder_spec))


@st.cache_resource(show_spinner="Ingesting PDF(s) — a large report can take a few minutes…")
def build_uploaded_index(sig: str, _files, _company: str, _fy: str, _embedder_spec: str) -> HybridIndex:
    from reportlens.ingest.chunk import chunk_blocks
    from reportlens.ingest.pdf import extract_pdf
    from reportlens.schemas import DocMeta

    chunks = []
    for f in _files:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(f.getvalue())
            path = tmp.name
        try:
            company = _company.strip() or Path(f.name).stem.replace("_", " ")
            meta = DocMeta(file=f.name, company=company, fiscal_year=_fy.strip() or "FY—", doc_type="annual_report")
            chunks += chunk_blocks(extract_pdf(path), meta)
        finally:
            os.unlink(path)
    if not chunks:
        raise ValueError("No text could be extracted — is this a text-based (not scanned) PDF?")
    return HybridIndex(chunks, _embedder(_embedder_spec))


@st.cache_resource(show_spinner="Loading reranker…")
def load_reranker(model: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model)


def _sig(files, company: str, fy: str, embedder_spec: str) -> str:
    h = hashlib.sha1()
    for f in files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    h.update(f"{company}|{fy}|{embedder_spec}".encode())
    return h.hexdigest()


s = get_settings()
st.title("📊 ReportLens")
st.caption("Ask questions about companies' annual reports — answers cited to the exact page.")

with st.sidebar:
    st.header("Source")
    source = st.radio("Documents", ["Upload PDF(s)", "Built-in demo corpus", "Index directory"],
                      help="Upload your own report, use the synthetic demo corpus, or point at a prebuilt index.")
    embedder_spec = st.selectbox(
        "Embedder",
        ["local:BAAI/bge-small-en-v1.5", "hashing:512"],
        help="BGE is semantic (better); hashing is instant with no download.",
    )
    uploaded, up_company, up_fy = None, "", ""
    if source == "Upload PDF(s)":
        uploaded = st.file_uploader("Annual report PDF(s)", type=["pdf"], accept_multiple_files=True)
        up_company = st.text_input("Company (for citations)", "", placeholder="e.g. Infosys")
        up_fy = st.text_input("Fiscal year", "", placeholder="e.g. FY2025")
        st.caption("Ingested in-browser and discarded — nothing is uploaded to a database or the repo.")
    index_dir = st.text_input("Index directory", s.index_dir, disabled=source != "Index directory")
    use_reranker = st.toggle("Cross-encoder reranker", value=False,
                             help="Reorders results with BAAI/bge-reranker-base. Slower, more accurate.")
    k = st.slider("Results (k)", 1, 10, 5)
    st.divider()
    col_c, col_y = st.columns(2)
    company = col_c.text_input("Company filter", "")
    fiscal_year = col_y.text_input("Fiscal year filter", "")

# --- Resolve the active index -----------------------------------------------------------------
if source == "Upload PDF(s)":
    if not uploaded:
        st.info("⬅️ Upload one or more annual-report PDFs in the sidebar to begin. "
                "Try it on a real report — nothing is stored.")
        st.stop()
    try:
        index = build_uploaded_index(_sig(uploaded, up_company, up_fy, embedder_spec), uploaded, up_company, up_fy, embedder_spec)
    except Exception as err:
        st.error(f"Could not ingest the PDF(s): {err}")
        st.stop()
    tables = sum(1 for c in index.chunks if c.kind == "table")
    st.success(f"Ingested {len(uploaded)} file(s) → {len(index.chunks)} chunks ({tables} tables). Ask away below.")
else:
    try:
        index = load_index(source, embedder_spec, index_dir)
    except Exception as err:
        st.error(f"Could not load the index: {err}")
        st.stop()

reranker = None
if use_reranker:
    try:
        reranker = load_reranker(s.reranker or "BAAI/bge-reranker-base")
    except Exception as err:
        st.warning(f"Reranker unavailable ({err}); continuing without it.")

st.sidebar.divider()
st.sidebar.subheader("Loaded documents")
st.sidebar.json(index.companies(), expanded=False)

default_q = "total borrowings" if source == "Built-in demo corpus" else "revenue from operations"
search_tab, ask_tab = st.tabs(["🔍 Search", "💬 Ask (agent)"])

with search_tab:
    query = st.text_input("Search the reports", default_q, key="search_q")
    if query:
        hits = index.search(query, k=k, company=company or None, fiscal_year=fiscal_year or None, reranker=reranker)
        if not hits:
            st.info("No results. Loosen the filters or try another query.")
        for rank, h in enumerate(hits, 1):
            badge = "📋 table" if h.chunk.kind == "table" else "📝 text"
            found_by = " + ".join(h.sources) if h.sources else "—"
            with st.expander(f"**{rank}. {h.chunk.cite()}**  ·  {badge}  ·  score {h.score:.3f}  ·  via {found_by}"):
                st.markdown(h.chunk.text)

with ask_tab:
    if not s.llm_api_key:
        st.info("Set `LLM_API_KEY` (and `LLM_BASE_URL`, `LLM_MODEL`) to enable the agent — locally in "
                "`.env`, or as Space/app secrets. The Search tab works without a key.")
    else:
        default_ask = ("How did Acme Motors' total borrowings change from FY2023 to FY2025?"
                       if source == "Built-in demo corpus" else "What was the company's revenue from operations, and how did it change year on year?")
        q = st.text_input("Ask a question", default_ask, key="ask_q")
        if st.button("Ask", type="primary") and q:
            from reportlens.agent import ask as run_ask
            from reportlens.agent import build_agent
            from reportlens.llm import OpenAICompatibleChat

            with st.spinner("Researching, calculating and verifying…"):
                try:
                    llm = OpenAICompatibleChat(s.llm_base_url, s.llm_api_key, s.llm_model)
                    agent = build_agent(llm, index, reranker, s.max_tool_rounds)
                    out = run_ask(agent, q)
                except Exception as err:
                    st.error(f"Agent failed: {err}")
                    st.stop()
            a = out["answer"]
            conf_color = {"high": "green", "medium": "orange", "low": "red"}.get(a["confidence"], "gray")
            st.markdown(f"### {a['answer']}")
            st.markdown(f"Confidence: :{conf_color}[**{a['confidence']}**]")
            if a["claims"]:
                st.subheader("Claims & citations")
                for i, c in enumerate(a["claims"], 1):
                    cites = "; ".join(out["sources"].get(cid, cid) for cid in c["citations"])
                    st.markdown(f"**[{i}]** {c['text']}  \n_{cites}_")
            if a["calculations"]:
                st.subheader("Calculations")
                for calc in a["calculations"]:
                    st.code(calc, language="text")
            if a["unsupported_claims"]:
                st.subheader("⚠️ Unsupported (flagged by verifier)")
                for u in a["unsupported_claims"]:
                    st.warning(u)
            with st.expander("Trace"):
                st.json(out["trace"])
