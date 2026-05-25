from __future__ import annotations

import time

from llm_demos.config import settings
from llm_demos.providers.base import response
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


def _provider_map() -> dict[str, object]:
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
        return await MockProvider().chat(request)

    key_name = KEYS.get(request.provider)
    if key_name and not getattr(settings, key_name):
        data = request.model_dump()
        data["provider"] = "mock"
        fallback = LLMChatRequest(**data)
        result = await MockProvider().chat(fallback)
        result.provider = request.provider
        result.error = f"{key_name.upper()} is not configured; returned mock response."
        return result

    provider = _provider_map()[request.provider]
    started = time.perf_counter()
    try:
        return await provider.chat(request)  # type: ignore[attr-defined]
    except Exception as exc:
        return response(
            request.provider,
            getattr(provider, "model", "unknown"),
            "",
            started,
            False,
            error=f"{type(exc).__name__}: {exc}",
        )
