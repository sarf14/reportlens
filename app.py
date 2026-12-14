"""ReportLens Streamlit UI.

    pip install -e ".[ui]"
    streamlit run app.py

Two modes:
  * Search  - the hybrid retriever, live. Enter a query and see the ranked chunks
              with page citations, fusion scores and which retriever (dense / bm25)
              found each one. Works fully offline, no API key.
  * Ask     - the full agent (research -> tools -> answer -> verify), rendered with
              its claims, citations, calculations and confidence. Needs LLM_API_KEY.

By default it loads a built-in synthetic corpus so the UI runs with zero setup;
point it at a real index (built with `python -m reportlens.ingest.build_index`)
from the sidebar.
"""
from __future__ import annotations

import os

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


@st.cache_resource(show_spinner="Loading index…")
def load_index(source: str, embedder_spec: str, index_dir: str) -> HybridIndex:
    embedder = make_embedder(embedder_spec, os.environ.get("EMBED_BASE_URL", ""), os.environ.get("EMBED_API_KEY", ""))
    if source == "Built-in demo corpus":
        from evals.corpus import build_chunks

        return HybridIndex(build_chunks(), embedder)
    return HybridIndex.load(index_dir, embedder)


@st.cache_resource(show_spinner="Loading reranker…")
def load_reranker(model: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model)


@st.cache_resource(show_spinner="Building agent…")
def load_agent(embedder_spec: str, index_dir: str, reranker_model: str):
    from reportlens.agent import build_agent
    from reportlens.llm import OpenAICompatibleChat

    s = get_settings()
    index = load_index("Index directory", embedder_spec, index_dir)
    reranker = load_reranker(reranker_model) if reranker_model else None
    llm = OpenAICompatibleChat(s.llm_base_url, s.llm_api_key, s.llm_model)
    return build_agent(llm, index, reranker, s.max_tool_rounds)


s = get_settings()
st.title("📊 ReportLens")
st.caption("Ask questions about companies' annual reports — answers cited to the exact page.")

with st.sidebar:
    st.header("Index")
    source = st.radio("Source", ["Built-in demo corpus", "Index directory"],
                      help="The demo corpus is synthetic and needs no setup.")
    embedder_spec = st.selectbox(
        "Embedder",
        ["local:BAAI/bge-small-en-v1.5", "hashing:512"],
        help="BGE is semantic (better); hashing is instant with no download.",
    )
    index_dir = st.text_input("Index directory", s.index_dir, disabled=source != "Index directory")
    use_reranker = st.toggle("Cross-encoder reranker", value=False,
                             help="Reorders results with BAAI/bge-reranker-base. Slower, more accurate.")
    k = st.slider("Results (k)", 1, 10, 5)
    st.divider()
    col_c, col_y = st.columns(2)
    company = col_c.text_input("Company filter", "")
    fiscal_year = col_y.text_input("Fiscal year", "")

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

docs = index.companies()
st.sidebar.divider()
st.sidebar.subheader("Available documents")
st.sidebar.json(docs, expanded=False)

search_tab, ask_tab = st.tabs(["🔍 Search", "💬 Ask (agent)"])

with search_tab:
    query = st.text_input("Search the reports", "total borrowings", key="search_q")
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
        st.info("Set `LLM_API_KEY` in your environment (see `.env.example`) to enable the agent. "
                "The Search tab works without a key.")
    else:
        q = st.text_input("Ask a question", "How did Acme Motors' total borrowings change from FY2023 to FY2025?", key="ask_q")
        if st.button("Ask", type="primary") and q:
            from reportlens.agent import ask as run_ask

            with st.spinner("Researching, calculating and verifying…"):
                try:
                    agent = load_agent(embedder_spec, index_dir, s.reranker if use_reranker else "")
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
