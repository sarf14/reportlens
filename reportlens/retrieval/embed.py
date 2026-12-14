"""Embedding backends behind one interface. BGE models expect a query instruction prefix."""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype("float32")


class LocalEmbedder:
    def __init__(self, model_name: str):
        import torch
        from sentence_transformers import SentenceTransformer  # optional heavy dependency

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.model.encode(texts, batch_size=32, show_progress_bar=len(texts) > 200))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self.model.encode([self.query_prefix + text]))[0]


class OpenAIEmbedder:
    def __init__(self, model: str, base_url: str, api_key: str):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.dim = len(self.embed_query("dimension probe"))

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 128):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 128])
            out += [d.embedding for d in resp.data]
        return _normalize(np.array(out))

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing. No downloads; used in tests and offline smoke runs."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in text.lower().split():
            tok = "".join(ch for ch in tok if ch.isalnum())
            if tok:
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


def make_embedder(spec: str, base_url: str = "", api_key: str = "") -> Embedder:
    kind, _, name = spec.partition(":")
    if kind == "local":
        return LocalEmbedder(name)
    if kind == "openai":
        return OpenAIEmbedder(name, base_url, api_key)
    if kind == "hashing":
        return HashingEmbedder(int(name or 512))
    raise ValueError(f"Unknown EMBEDDER spec '{spec}'. Use local:<model>, openai:<model> or hashing:<dim>.")
