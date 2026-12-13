"""Deterministic citation check, run after the LLM answers.

For every claim we require (1) at least one citation, (2) every cited chunk_id to be a chunk the
agent actually retrieved, and (3) every number in the claim to appear in a cited chunk or in a
calculator result. Claims that fail are reported as unsupported; this is the hallucination guard
and the main faithfulness metric in the evals."""
from __future__ import annotations

import re

from reportlens.schemas import Answer, Chunk

NUM = re.compile(r"(?<![A-Za-z])-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    text = re.sub(r"\bFY\s?\d{2,4}\b", " ", text, flags=re.I)
    out = []
    for m in NUM.findall(text):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if 1990 <= v <= 2100 and float(v).is_integer():  # years
            continue
        out.append(v)
    return out


def _supported(value: float, source_numbers: list[float], calc_results: list[float]) -> bool:
    for s in source_numbers:
        if abs(s - value) < 1e-6:
            return True
    for r in calc_results:
        # A ratio 0.1602 may be stated as 16.02%, and -23.24 as "a 23.24% decrease".
        for cand in (r, r * 100, abs(r), abs(r * 100)):
            for nd in range(0, 4):
                if abs(round(cand, nd) - value) < 1e-9:
                    return True
    return False


def verify_answer(answer: Answer, seen: dict[str, Chunk], calc_results: list[float]) -> Answer:
    unsupported: list[str] = []
    for claim in answer.claims:
        cited = [seen[c] for c in claim.citations if c in seen]
        if not cited or len(cited) != len(claim.citations):
            unsupported.append(f"{claim.text} [citation missing or not retrieved]")
            continue
        src_nums = [n for c in cited for n in _numbers(c.text)]
        missing = [v for v in _numbers(claim.text) if not _supported(v, src_nums, calc_results)]
        if missing:
            unsupported.append(f"{claim.text} [numbers not in sources: {', '.join(f'{m:g}' for m in missing)}]")
    answer.unsupported_claims = unsupported
    if unsupported and answer.confidence == "high":
        answer.confidence = "medium"
    return answer
