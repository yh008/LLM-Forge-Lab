from __future__ import annotations

import time

from llm_demos.config import settings
from llm_demos.core.database import add_chat_message, record_usage
from llm_demos.providers.base import ChatProvider, response
from llm_demos.providers.mock import MockProvider
from llm_demos.providers.real import (
    ClaudeProvider,
    GeminiProvider,
    MiniMaxProvider,
    OpenAIProvider,
    TongyiProvider,
    ZhipuProvider,
)
from llm_demos.schemas import LLMChatRequest, LLMChatResponse


KEYS = {
    "openai": "openai_api_key",
    "claude": "anthropic_api_key",
    "gemini": "gemini_api_key",
    "tongyi": "dashscope_api_key",
    "zhipu": "zai_api_key",
    "minimax": "minimax_api_key",
}


def _provider_map() -> dict[str, ChatProvider]:
    return {
        "mock": MockProvider(),
        "openai": OpenAIProvider(),
        "claude": ClaudeProvider(),
        "gemini": GeminiProvider(),
        "tongyi": TongyiProvider(),
        "zhipu": ZhipuProvider(),
        "minimax": MiniMaxProvider(),
    }


async def chat(request: LLMChatRequest) -> LLMChatResponse:
    if request.provider == "mock" or settings.is_mock:
        result = await MockProvider().chat(request)
        _record_observability(request, result)
        return result

    key_name = KEYS.get(request.provider)
    if key_name and not getattr(settings, key_name):
        data = request.model_dump()
        data["provider"] = "mock"
        fallback = LLMChatRequest(**data)
        result = await MockProvider().chat(fallback)
        result.provider = request.provider
        result.error = f"{key_name.upper()} is not configured; returned mock response."
        _record_observability(request, result)
        return result

    provider = _provider_map()[request.provider]
    started = time.perf_counter()
    try:
        result = await provider.chat(request)
        _record_observability(request, result)
        return result
    except Exception as exc:
        return response(
            request.provider,
            getattr(provider, "model", "unknown"),
            "",
            started,
            False,
            error=f"{type(exc).__name__}: {exc}",
        )


def _record_observability(request: LLMChatRequest, result: LLMChatResponse) -> None:
    usage = result.usage or {}
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or len(request.message))
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or len(result.text))
    cost_usd = (
        input_tokens * settings.cost_input_per_1m / 1_000_000
        + output_tokens * settings.cost_output_per_1m / 1_000_000
    )
    record_usage(result.provider, result.model, input_tokens, output_tokens, cost_usd, result.latency_ms)
    if request.user_id is not None:
        add_chat_message(request.user_id, request.provider, "user", request.message)
        add_chat_message(request.user_id, result.provider, "assistant", result.text)
