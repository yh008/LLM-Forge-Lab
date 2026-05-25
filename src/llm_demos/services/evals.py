from __future__ import annotations

import json
from pathlib import Path

from llm_demos.providers.registry import chat
from llm_demos.schemas import EvalRunRequest, LLMChatRequest


EVAL_FILE = Path(__file__).resolve().parents[3] / "examples" / "eval_cases.json"


async def run_eval(request: EvalRunRequest) -> dict[str, object]:
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))[: request.sample_limit]
    rows = []
    for case in cases:
        result = await chat(LLMChatRequest(provider=request.provider, message=case["input"]))
        text = result.text.lower()
        expected = case["expected_keywords"]
        hits = [keyword for keyword in expected if keyword.lower() in text]
        rows.append(
            {
                "input": case["input"],
                "expected_keywords": expected,
                "matched_keywords": hits,
                "score": round(len(hits) / len(expected), 2),
                "latency_ms": result.latency_ms,
                "mocked": result.mocked,
            }
        )
    avg = round(sum(row["score"] for row in rows) / len(rows), 2) if rows else 0
    return {"average_score": avg, "rows": rows}

