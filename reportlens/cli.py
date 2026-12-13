"""Ask from the terminal:   python -m reportlens.cli "How did Infosys' operating margin change from FY2023 to FY2025?" """
from __future__ import annotations

import sys

from reportlens.agent import ask
from reportlens.factory import make_agent


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    agent, _ = make_agent()
    out = ask(agent, " ".join(sys.argv[1:]))
    a = out["answer"]
    print(a["answer"], "\n")
    for i, c in enumerate(a["claims"], 1):
        cites = "; ".join(out["sources"].get(cid, cid) for cid in c["citations"])
        print(f"  [{i}] {c['text']}  ({cites})")
    for calc in a["calculations"]:
        print(f"  calc: {calc}")
    if a["unsupported_claims"]:
        print("\n  ⚠ unsupported:", *a["unsupported_claims"], sep="\n    ")
    print(f"\n  confidence: {a['confidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
