"""Agent tests with a scripted fake LLM: they check the graph wiring, tool execution, the citation
verifier and the retry loop, without any network calls."""
import json

from reportlens.agent import ask, build_agent
from reportlens.ingest.build_index import read_manifest
from reportlens.ingest.chunk import chunk_blocks
from reportlens.ingest.pdf import extract_pdf
from reportlens.retrieval.embed import HashingEmbedder
from reportlens.retrieval.index import HybridIndex
from reportlens.tools.calculator import calculate


def _index(data_dir):
    chunks = []
    for meta in read_manifest(data_dir / "manifest.csv"):
        chunks += chunk_blocks(extract_pdf(data_dir / "raw" / meta.file), meta)
    return HybridIndex(chunks, HashingEmbedder())


def _call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedLLM:
    """Plays a fixed research plan, then answers using chunk_ids it saw in tool results."""

    def __init__(self, bad_first_answer=False):
        self.calls = 0
        self.bad_first_answer = bad_first_answer
        self.answers = 0

    def chat(self, messages, tools=None, json_mode=False):
        self.calls += 1
        if not json_mode:
            n_tool_msgs = sum(1 for m in messages if m["role"] == "tool")
            if n_tool_msgs == 0:
                return {"role": "assistant", "content": None, "tool_calls": [
                    _call(1, "search_reports", query="total borrowings", company="Acme", fiscal_year="FY2024"),
                    _call(2, "search_reports", query="total borrowings", company="Acme", fiscal_year="FY2025"),
                ]}
            if n_tool_msgs == 2:
                return {"role": "assistant", "content": None, "tool_calls": [_call(3, "calculate", expression="(1,420-1,850)/1,850*100")]}
            return {"role": "assistant", "content": "Debt fell from 1,850 to 1,420 crore."}
        # JSON answer: find the table chunk ids from tool results.
        ids = {}
        for m in messages:
            if m["role"] == "tool":
                data = json.loads(m["content"])
                if isinstance(data, list):
                    for h in data:
                        if h["kind"] == "table":
                            ids[h["fiscal_year"]] = h["chunk_id"]
        self.answers += 1
        bad = self.bad_first_answer and self.answers == 1
        claims = [
            {"text": "Acme Motors' total borrowings were Rs 1,850 crore in FY2024.", "citations": [ids["FY2024"]]},
            {"text": "They fell to Rs 1,420 crore in FY2025, a 23.24% decrease.", "citations": [ids["FY2025"]]},
        ]
        if bad:
            claims.append({"text": "Debt will fall to Rs 900 crore next year.", "citations": [ids["FY2025"]]})
        return {"role": "assistant", "content": json.dumps({
            "answer": "Acme Motors cut total borrowings from Rs 1,850 crore to Rs 1,420 crore, down 23.24%.",
            "claims": claims,
            "calculations": ["(1420-1850)/1850*100 = -23.243243"],
            "confidence": "high",
        })}


def test_agent_answers_with_verified_citations(data_dir):
    llm = ScriptedLLM()
    out = ask(build_agent(llm, _index(data_dir)), "How did Acme Motors' debt change from FY2024 to FY2025?")
    ans = out["answer"]
    assert ans["unsupported_claims"] == []
    assert ans["confidence"] == "high"
    assert len(out["sources"]) == 2 and all("Acme Motors" in s for s in out["sources"].values())
    steps = [t["step"] for t in out["trace"]]
    assert steps.count("search") == 2 and "calculate" in steps and steps[-1] == "verify"


def test_unsupported_claim_triggers_one_revision(data_dir):
    llm = ScriptedLLM(bad_first_answer=True)
    out = ask(build_agent(llm, _index(data_dir)), "How did Acme Motors' debt change?")
    assert llm.answers == 2  # verifier sent it back once
    assert out["answer"]["unsupported_claims"] == []


def test_calculator_is_safe_and_exact():
    assert calculate("(4,780-4,120)/4,120*100")["result"] == round((4780 - 4120) / 4120 * 100, 6)
    assert "error" in calculate("__import__('os').system('ls')")
    assert "error" in calculate("1/0")
