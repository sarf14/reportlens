"""PDF parsing that keeps tables intact.

Annual reports put most of the numbers that matter (revenue, debt, segment results) in tables.
Naive text extraction flattens those into word soup, so we pull tables out separately with
pdfplumber and render them as markdown, which LLMs read reliably. The prose on each page is
extracted with the table regions removed, so numbers are not indexed twice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber


@dataclass
class PageBlock:
    page: int
    kind: str  # "text" | "table"
    text: str


def table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[_clean_cell(c) for c in r] for r in rows if r and any(c not in (None, "") for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _clean_cell(c: str | None) -> str:
    return re.sub(r"\s+", " ", (c or "")).strip().replace("|", "/")


def extract_pdf(path: str | Path, min_table_rows: int = 2) -> list[PageBlock]:
    blocks: list[PageBlock] = []
    with pdfplumber.open(str(path)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            kept = [t for t in tables if len(t.extract() or []) >= min_table_rows]
            for t in kept:
                md = table_to_markdown(t.extract())
                if md:
                    blocks.append(PageBlock(pno, "table", md))
            # Prose with table areas filtered out.
            prose_page = page
            for t in kept:
                bbox = t.bbox
                prose_page = prose_page.filter(lambda obj, b=bbox: not _inside(obj, b))
            text = prose_page.extract_text() or ""
            text = re.sub(r"[ \t]+", " ", text).strip()
            if text:
                blocks.append(PageBlock(pno, "text", text))
    return blocks


def _inside(obj: dict, bbox: tuple[float, float, float, float]) -> bool:
    if "x0" not in obj or "top" not in obj:
        return False
    x0, top, x1, bottom = bbox
    cx = (obj["x0"] + obj.get("x1", obj["x0"])) / 2
    cy = (obj["top"] + obj.get("bottom", obj["top"])) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom
