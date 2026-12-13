"""Settings from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Any OpenAI-compatible chat endpoint: DeepSeek, OpenAI, Groq, vLLM, Ollama.
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.deepseek.com"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "deepseek-chat"))

    # Embeddings: "local:<sentence-transformers model>" or "openai:<model>" (OpenAI-compatible API).
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "local:BAAI/bge-small-en-v1.5"))
    embed_base_url: str = field(default_factory=lambda: _env("EMBED_BASE_URL", "https://api.openai.com/v1"))
    embed_api_key: str = field(default_factory=lambda: _env("EMBED_API_KEY"))

    # Optional cross-encoder reranker (sentence-transformers). Empty disables it.
    reranker: str = field(default_factory=lambda: _env("RERANKER", "BAAI/bge-reranker-base"))

    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "data"))
    index_dir: str = field(default_factory=lambda: _env("INDEX_DIR", "data/index"))

    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "8")))
    max_tool_rounds: int = field(default_factory=lambda: int(_env("MAX_TOOL_ROUNDS", "8")))


def get_settings() -> Settings:
    return Settings()
