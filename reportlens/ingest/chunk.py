"""Chunking with metadata. Text is split on paragraph boundaries into ~350-word windows with
overlap; each table stays whole (split by rows only if huge, repeating the header) because a
table row is meaningless without its column headers."""
from __future__ import annotations

import hashlib
import re

from reportlens.ingest.pdf import PageBlock
from reportlens.schemas import Chunk, DocMeta

HEADING = re.compile(r"^(?:[A-Z][A-Z &/,\-]{6,80}|\d+(?:\.\d+)*\s+[A-Z][^\n]{3,80})$")


def _words(s: str) -> int:
    return len(s.split())


def _guess_section(text: str) -> str:
    for line in text.splitlines()[:6]:
        line = line.strip()
        if HEADING.match(line):
            return line[:80]
    return ""


def split_text(text: str, max_words: int = 350, overlap_words: int = 50) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9•\-])", text) if p.strip()]
    out, cur = [], []
    for p in paras:
        if cur and _words(" ".join(cur)) + _words(p) > max_words:
            out.append(" ".join(cur))
            tail = " ".join(cur).split()[-overlap_words:]
            cur = [" ".join(tail)]
        cur.append(p)
    if cur:
        out.append(" ".join(cur))
    # Hard-split any single paragraph that is still too long.
    final = []
    for c in out:
        w = c.split()
        if len(w) <= max_words * 1.5:
            final.append(c)
        else:
            step = max_words - overlap_words
            final += [" ".join(w[i : i + max_words]) for i in range(0, len(w), step)]
    return final


def split_table(md: str, max_rows: int = 40) -> list[str]:
    lines = md.splitlines()
    head, body = lines[:2], lines[2:]
    if len(body) <= max_rows:
        return [md]
    return ["\n".join(head + body[i : i + max_rows]) for i in range(0, len(body), max_rows)]


def chunk_blocks(blocks: list[PageBlock], meta: DocMeta) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ""
    for b in blocks:
        if b.kind == "text":
            section = _guess_section(b.text) or section
            pieces = split_text(b.text)
        else:
            pieces = split_table(b.text)
        for i, piece in enumerate(pieces):
            raw = f"{meta.file}|{b.page}|{b.kind}|{i}|{piece[:64]}"
            cid = hashlib.sha1(raw.encode()).hexdigest()[:12]
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    company=meta.company,
                    fiscal_year=meta.fiscal_year,
                    doc_type=meta.doc_type,
                    source_file=meta.file,
                    page=b.page,
                    kind=b.kind,  # type: ignore[arg-type]
                    section=section,
                    text=piece,
                )
            )
    return chunks
