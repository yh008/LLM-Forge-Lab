from __future__ import annotations

import time

from llm_demos.providers.base import ChatProvider, response
from llm_demos.schemas import LLMChatRequest, LLMChatResponse


class MockProvider(ChatProvider):
    name = "mock"
    model = "mock-local"
    mocked = True

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        text = (
            f"[Mock] provider={request.provider}. "
            f"我收到了你的问题：{request.message}. "
            "这是一个离线可运行的演示响应；配置 API key 并设置 DEMO_MODE=real 后会调用真实模型。"
        )
        return response(self.name, self.model, text, started, True, {"prompt_tokens": len(request.message)})

