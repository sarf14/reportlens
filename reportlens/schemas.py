"""Core data shapes."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocMeta(BaseModel):
    """One source document, as listed in data/manifest.csv."""

    file: str
    company: str
    fiscal_year: str  # e.g. "FY2025"
    doc_type: Literal["annual_report", "earnings_call", "other"] = "annual_report"


class Chunk(BaseModel):
    chunk_id: str
    company: str
    fiscal_year: str
    doc_type: str
    source_file: str
    page: int  # 1-based page in the PDF, used for citations
    kind: Literal["text", "table"]
    section: str = ""
    text: str

    def cite(self) -> str:
        return f"{self.company} {self.fiscal_year} {self.doc_type.replace('_', ' ')}, p.{self.page}"


class Hit(BaseModel):
    chunk: Chunk
    score: float
    sources: list[str] = Field(default_factory=list)  # which retrievers found it: "dense", "bm25"


class Claim(BaseModel):
    text: str
    citations: list[str] = Field(description="chunk_ids that support this claim")


class Answer(BaseModel):
    answer: str = Field(description="Direct answer to the question, 2-6 sentences.")
    claims: list[Claim] = Field(default_factory=list)
    calculations: list[str] = Field(default_factory=list, description="Each calculation done, e.g. '(512-430)/430 = 19.07%'.")
    confidence: Literal["high", "medium", "low"] = "medium"
    unsupported_claims: list[str] = Field(default_factory=list, description="Filled by the citation verifier.")
