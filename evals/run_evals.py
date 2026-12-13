"""Evaluate ReportLens on a golden question set.

    python evals/run_evals.py evals/golden.jsonl [--out evals/results.json]

Each line of golden.jsonl:
  {"id": "q1", "question": "...", "expected_numbers": [1420, -23.24], "expected_pages": {"Acme Motors|FY2025": [2]},
   "tolerance": 0.01, "type": "lookup|multi_year|comparison|unanswerable"}

Metrics (per question, then averaged):
  numeric_accuracy  share of expected_numbers found in the answer text (relative tolerance)
  citation_hit      1 if any cited source is on an expected page, else 0 (skipped if no pages given)
  faithfulness      1 - unsupported_claims / claims (from the deterministic verifier)
  abstained_ok      for "unanswerable" questions: 1 if the agent said the documents do not say
  latency_s, tool_calls
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlens.agent import ask  # noqa: E402
from reportlens.factory import make_agent  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ABSTAIN = re.compile(r"not (?:disclosed|available|mentioned|found|reported)|do(?:es)? not (?:contain|mention|disclose)|no (?:information|data)", re.I)


def numbers_in(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in NUM.findall(text)]


def numeric_hit(expected: float, found: list[float], tol: float) -> bool:
    return any(abs(f - expected) <= tol * max(1.0, abs(expected)) or abs(abs(f) - abs(expected)) <= tol * max(1.0, abs(expected)) for f in found)


def score(case: dict, out: dict) -> dict:
    a = out["answer"]
    text = a["answer"] + " " + " ".join(c["text"] for c in a["claims"])
    found = numbers_in(text)
    res: dict = {"id": case["id"], "type": case.get("type", "lookup")}
    exp = case.get("expected_numbers") or []
    if exp:
        tol = case.get("tolerance", 0.01)
        res["numeric_accuracy"] = sum(numeric_hit(e, found, tol) for e in exp) / len(exp)
    pages = case.get("expected_pages") or {}
    if pages:
        cited = out["sources"].values()
        res["citation_hit"] = int(any(
            f"{key.split('|')[0]} {key.split('|')[1]}" in src and any(f"p.{p}" == src.rsplit(", ", 1)[-1] for p in plist)
            for key, plist in pages.items() for src in cited
        ))
    n_claims = len(a["claims"]) or 1
    res["faithfulness"] = 1 - len(a["unsupported_claims"]) / n_claims
    if case.get("type") == "unanswerable":
        res["abstained_ok"] = int(bool(ABSTAIN.search(a["answer"])))
    res["tool_calls"] = sum(1 for t in out["trace"] if t["step"] in {"search", "calculate"})
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("--out", default="evals/results.json")
    args = ap.parse_args()
    cases = [json.loads(l) for l in Path(args.golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    agent, _ = make_agent()
    rows = []
    for case in cases:
        t0 = time.time()
        try:
            out = ask(agent, case["question"])
            row = score(case, out)
        except Exception as err:
            row = {"id": case["id"], "error": str(err)[:200], "numeric_accuracy": 0, "faithfulness": 0}
        row["latency_s"] = round(time.time() - t0, 2)
        rows.append(row)
        print(json.dumps(row))
    summary = {
        m: round(mean(r[m] for r in rows if m in r), 3)
        for m in ("numeric_accuracy", "citation_hit", "faithfulness", "abstained_ok", "latency_s", "tool_calls")
        if any(m in r for r in rows)
    }
    summary["n"] = len(rows)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
