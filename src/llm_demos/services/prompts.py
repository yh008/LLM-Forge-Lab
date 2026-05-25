from __future__ import annotations

import json

from llm_demos.providers.registry import chat
from llm_demos.schemas import LLMChatRequest, PromptRunRequest


def build_prompt(request: PromptRunRequest) -> LLMChatRequest:
    if request.style == "role":
        return LLMChatRequest(
            provider="mock",
            system="You are a senior LLM application mentor. Answer in concise Chinese.",
            message=request.task,
        )
    if request.style == "few_shot":
        return LLMChatRequest(
            provider="mock",
            system="Follow the examples and answer with the same compact style.",
            message=(
                "Example: RAG -> 检索相关资料，再让模型基于资料回答。\n"
                "Example: MCP -> 让模型通过标准协议调用外部工具。\n"
                f"Task: {request.task}"
            ),
        )
    if request.style == "json":
        return LLMChatRequest(
            provider="mock",
            system="Return strict JSON with keys summary, steps, risks.",
            message=request.task,
        )
    return LLMChatRequest(provider="mock", message=request.task)


async def run_prompt(request: PromptRunRequest) -> dict[str, object]:
    llm_request = build_prompt(request)
    result = await chat(llm_request)
    parsed = None
    if request.style == "json":
        try:
            parsed = json.loads(result.text)
        except json.JSONDecodeError:
            parsed = {
                "summary": result.text,
                "steps": ["调整 prompt，让模型输出严格 JSON"],
                "risks": ["真实模型可能返回 Markdown 包裹的 JSON"],
            }
    return {"prompt": llm_request.model_dump(), "response": result.model_dump(), "parsed": parsed}

