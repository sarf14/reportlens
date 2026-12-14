"""ReportLens agent (LangGraph):

    research ──(tool calls?)──► tools ──► research ... ──► answer ──► verify ──(unsupported & retry left?)──► answer
                                                                          └──► END

* research : LLM with three tools. It breaks the question into sub-queries (per company, per year),
             searches, and uses the calculator for every derived number.
* answer   : forces a structured, cited Answer (JSON mode + Pydantic, one repair retry).
* verify   : deterministic citation/number check (verify.py). If claims are unsupported, the
             answer step runs once more with the problems listed.
"""
from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from reportlens.llm import ChatModel
from reportlens.retrieval.index import HybridIndex, Reranker
from reportlens.schemas import Answer, Chunk
from reportlens.tools.calculator import calculate
from reportlens.verify import verify_answer

SYSTEM_PROMPT = """You are a careful equity-research analyst answering questions about Indian listed
companies using ONLY their annual reports and earnings-call transcripts, retrieved with tools.

Available documents: {catalog}

How to work:
- Break comparative or multi-year questions into separate searches (one company and year at a time).
- Prefer table chunks for figures. Note units (Rs crore, Rs lakh, %, Rs million) and never mix them.
- Use the calculate tool for EVERY derived number (growth, margin, difference, ratio). Do not do arithmetic yourself.
- If the documents do not contain the answer, say so plainly. Never use outside knowledge for figures.
When you have enough evidence, reply with a brief plain-text summary of what you found and no tool calls."""

ANSWER_PROMPT = """Now write the final answer as JSON matching this schema:
{schema}
Rules:
- Every factual claim goes in "claims" with the chunk_ids (from search results above) that support it.
- Every number in a claim must appear in a cited chunk or be the result of a calculate call.
- List each calculation in "calculations" as "<expression> = <result>".
- confidence: "high" only if every figure came straight from a table chunk or a calculation on table figures."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "description": "Hybrid keyword + semantic search over the annual reports. Returns chunks with chunk_id, company, fiscal_year, page, kind (text/table) and text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'total borrowings' or 'reasons for margin decline'."},
                    "company": {"type": "string", "description": "Optional company filter (substring match)."},
                    "fiscal_year": {"type": "string", "description": "Optional, e.g. 'FY2025'."},
                    "k": {"type": "integer", "description": "Number of results, default 5, max 6."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression exactly, e.g. '(4780-4120)/4120*100'. Commas in numbers are fine.",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the companies and fiscal years available.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _append(left: list, right: list) -> list:
    return left + right


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class State(TypedDict, total=False):
    question: str
    messages: Annotated[list[dict], _append]
    seen: Annotated[dict[str, dict], _merge]  # chunk_id -> chunk, everything retrieved so far
    calc_results: Annotated[list[float], _append]
    rounds: int
    answer: dict
    answer_attempts: int
    trace: Annotated[list[dict], _append]


def build_agent(llm: ChatModel, index: HybridIndex, reranker: Reranker | None = None, max_tool_rounds: int = 8,
                max_chunk_chars: int = 700):
    catalog = json.dumps(index.companies())

    def research(state: State) -> dict:
        msgs = state.get("messages") or []
        new: list[dict] = []
        if not msgs:
            new = [
                {"role": "system", "content": SYSTEM_PROMPT.format(catalog=catalog)},
                {"role": "user", "content": state["question"]},
            ]
        reply = llm.chat(msgs + new, tools=TOOLS)
        return {"messages": new + [reply], "trace": [{"step": "research", "tool_calls": len(reply.get("tool_calls") or [])}]}

    def run_tools(state: State) -> dict:
        calls = state["messages"][-1].get("tool_calls") or []
        out_msgs, seen, calcs, trace = [], {}, [], []
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "search_reports":
                k = max(1, min(int(args.get("k") or 4), 5))
                hits = index.search(args.get("query", ""), k=k, company=args.get("company"), fiscal_year=args.get("fiscal_year"), reranker=reranker)
                for h in hits:
                    seen[h.chunk.chunk_id] = h.chunk.model_dump()
                # Tool results accumulate across rounds in the message history, so keep each chunk
                # compact: a big k x long-text payload can blow small context / token-per-minute limits.
                result: Any = [
                    {"chunk_id": h.chunk.chunk_id, "company": h.chunk.company, "fiscal_year": h.chunk.fiscal_year,
                     "page": h.chunk.page, "kind": h.chunk.kind, "text": h.chunk.text[:max_chunk_chars]}
                    for h in hits
                ] or {"note": "No results. Try another query or check the filters with list_documents."}
                trace.append({"step": "search", "args": args, "hits": [(h.chunk.chunk_id, h.chunk.cite()) for h in hits]})
            elif name == "calculate":
                result = calculate(str(args.get("expression", "")))
                if "result" in result:
                    calcs.append(result["result"])
                trace.append({"step": "calculate", **result})
            elif name == "list_documents":
                result = index.companies()
            else:
                result = {"error": f"unknown tool {name}"}
            out_msgs.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        return {"messages": out_msgs, "seen": seen, "calc_results": calcs, "rounds": state.get("rounds", 0) + 1, "trace": trace}

    def after_research(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if last.get("tool_calls") and state.get("rounds", 0) < max_tool_rounds else "answer"

    def answer(state: State) -> dict:
        msgs = list(state["messages"])
        if msgs[-1].get("tool_calls"):
            msgs = msgs[:-1]  # budget exhausted with an unanswered call
        msgs.append({"role": "user", "content": ANSWER_PROMPT.format(schema=json.dumps(Answer.model_json_schema()))})
        prev = state.get("answer")
        if prev and prev.get("unsupported_claims"):
            msgs.append({"role": "user", "content": "Your previous answer had unsupported claims:\n- "
                         + "\n- ".join(prev["unsupported_claims"]) + "\nFix or remove them. Cite only chunk_ids you were shown."})
        err = ""
        for _ in range(2):
            reply = llm.chat(msgs, json_mode=True)
            try:
                ans = Answer.model_validate_json(reply.get("content") or "")
                return {"answer": ans.model_dump(), "answer_attempts": state.get("answer_attempts", 0) + 1,
                        "trace": [{"step": "answer", "claims": len(ans.claims)}]}
            except ValidationError as e:
                err = str(e)[:400]
                msgs += [reply, {"role": "user", "content": f"Invalid JSON for the schema: {err}. Return corrected JSON only."}]
        fallback = Answer(answer="I could not produce a well-formed answer.", confidence="low")
        return {"answer": fallback.model_dump(), "answer_attempts": state.get("answer_attempts", 0) + 1,
                "trace": [{"step": "answer", "error": err}]}

    def verify(state: State) -> dict:
        seen = {cid: Chunk(**c) for cid, c in (state.get("seen") or {}).items()}
        ans = verify_answer(Answer(**state["answer"]), seen, state.get("calc_results") or [])
        return {"answer": ans.model_dump(), "trace": [{"step": "verify", "unsupported": len(ans.unsupported_claims)}]}

    def after_verify(state: State) -> str:
        if state["answer"].get("unsupported_claims") and state.get("answer_attempts", 0) < 2:
            return "answer"
        return "end"

    g = StateGraph(State)
    g.add_node("research", research)
    g.add_node("tools", run_tools)
    g.add_node("answer", answer)
    g.add_node("verify", verify)
    g.set_entry_point("research")
    g.add_conditional_edges("research", after_research, {"tools": "tools", "answer": "answer"})
    g.add_edge("tools", "research")
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", after_verify, {"answer": "answer", "end": END})
    return g.compile()


def ask(agent, question: str) -> dict:
    final = agent.invoke({"question": question}, {"recursion_limit": 60})
    sources = {cid: Chunk(**c).cite() for cid, c in (final.get("seen") or {}).items()}
    cited = {cid for cl in final["answer"].get("claims", []) for cid in cl.get("citations", [])}
    return {
        "answer": final["answer"],
        "sources": {cid: sources[cid] for cid in cited if cid in sources},
        "trace": final.get("trace", []),
    }
