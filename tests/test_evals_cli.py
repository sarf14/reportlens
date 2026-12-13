import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_run_evals():
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_scoring():
    ev = _load_run_evals()
    out = {
        "answer": {"answer": "Debt fell from Rs 1,850 crore to Rs 1,420 crore, a 23.24% decrease.",
                   "claims": [{"text": "x", "citations": ["a"]}, {"text": "y", "citations": ["b"]}],
                   "unsupported_claims": ["y"], "calculations": [], "confidence": "medium"},
        "sources": {"a": "Acme Motors FY2025 annual report, p.2"},
        "trace": [{"step": "search"}, {"step": "calculate"}, {"step": "verify"}],
    }
    case = {"id": "t", "expected_numbers": [1420, -23.24], "expected_pages": {"Acme Motors|FY2025": [2]}}
    s = ev.score(case, out)
    assert s["numeric_accuracy"] == 1.0
    assert s["citation_hit"] == 1
    assert s["faithfulness"] == 0.5
    assert s["tool_calls"] == 2


def test_build_index_cli_offline(data_dir, tmp_path):
    env = {**os.environ, "DATA_DIR": str(data_dir), "INDEX_DIR": str(tmp_path / "idx"), "EMBEDDER": "hashing:256",
           "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "reportlens.ingest.build_index"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Indexed" in r.stdout and (tmp_path / "idx" / "chunks.jsonl").exists()
