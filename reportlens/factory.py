"""Wire real dependencies from settings."""
from __future__ import annotations

from reportlens.agent import build_agent
from reportlens.config import Settings, get_settings
from reportlens.llm import OpenAICompatibleChat
from reportlens.retrieval.embed import make_embedder
from reportlens.retrieval.index import CrossEncoderReranker, HybridIndex


def make_agent(settings: Settings | None = None):
    s = settings or get_settings()
    if not s.llm_api_key:
        raise RuntimeError("Set LLM_API_KEY (see .env.example).")
    index = HybridIndex.load(s.index_dir, make_embedder(s.embedder, s.embed_base_url, s.embed_api_key))
    reranker = CrossEncoderReranker(s.reranker) if s.reranker else None
    llm = OpenAICompatibleChat(s.llm_base_url, s.llm_api_key, s.llm_model)
    return build_agent(llm, index, reranker, s.max_tool_rounds), index
