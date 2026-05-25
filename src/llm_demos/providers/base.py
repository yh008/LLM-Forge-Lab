from __future__ import annotations

import time
from abc import ABC, abstractmethod

from llm_demos.schemas import LLMChatRequest, LLMChatResponse


class ChatProvider(ABC):
    name: str
    model: str
    mocked = False

    @abstractmethod
    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        raise NotImplementedError


def response(
    provider: str,
    model: str,
    text: str,
    started: float,
    mocked: bool,
    usage: dict[str, object] | None = None,
    error: str | None = None,
) -> LLMChatResponse:
    return LLMChatResponse(
        provider=provider,
        model=model,
        text=text,
        usage=usage or {},
        latency_ms=int((time.perf_counter() - started) * 1000),
        mocked=mocked,
        error=error,
    )

