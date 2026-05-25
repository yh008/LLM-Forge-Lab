from __future__ import annotations

import asyncio
import time

import httpx

from llm_demos.config import settings
from llm_demos.providers.base import ChatProvider, response
from llm_demos.schemas import LLMChatRequest, LLMChatResponse


class OpenAIProvider(ChatProvider):
    name = "openai"
    model = settings.openai_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        result = await client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.message},
            ],
            temperature=request.temperature,
        )
        return response(self.name, self.model, result.output_text, started, False, getattr(result, "usage", {}) or {})


class ClaudeProvider(ChatProvider):
    name = "claude"
    model = settings.anthropic_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        result = await client.messages.create(
            model=self.model,
            system=request.system,
            messages=[{"role": "user", "content": request.message}],
            max_tokens=800,
            temperature=request.temperature,
        )
        text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")
        return response(self.name, self.model, text, started, False, getattr(result, "usage", {}) or {})


class GeminiProvider(ChatProvider):
    name = "gemini"
    model = settings.gemini_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.gemini_api_key)

        def run() -> object:
            return client.models.generate_content(
                model=self.model,
                contents=request.message,
                config=types.GenerateContentConfig(
                    system_instruction=request.system,
                    temperature=request.temperature,
                ),
            )

        result = await asyncio.to_thread(run)
        return response(self.name, self.model, getattr(result, "text", ""), started, False)


class TongyiProvider(ChatProvider):
    name = "tongyi"
    model = settings.dashscope_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=settings.dashscope_api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        result = await client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.message},
            ],
            temperature=request.temperature,
        )
        text = result.choices[0].message.content or ""
        return response(self.name, self.model, text, started, False, getattr(result, "usage", {}) or {})


class ZhipuProvider(ChatProvider):
    name = "zhipu"
    model = settings.zai_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        from zhipuai import ZhipuAI

        client = ZhipuAI(api_key=settings.zai_api_key)

        def run() -> object:
            return client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.message},
                ],
                temperature=request.temperature,
            )

        result = await asyncio.to_thread(run)
        text = result.choices[0].message.content or ""
        return response(self.name, self.model, text, started, False, getattr(result, "usage", {}) or {})


class MiniMaxProvider(ChatProvider):
    name = "minimax"
    model = settings.minimax_model

    async def chat(self, request: LLMChatRequest) -> LLMChatResponse:
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=60) as client:
            result = await client.post(
                f"{settings.minimax_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.minimax_api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": request.system},
                        {"role": "user", "content": request.message},
                    ],
                    "temperature": request.temperature,
                },
            )
            result.raise_for_status()
        data = result.json()
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return response(self.name, self.model, text, started, False, data.get("usage", {}))

