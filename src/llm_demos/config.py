from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    demo_mode: str = _env("DEMO_MODE", "mock")
    database_url: str = _env("DATABASE_URL", "sqlite:///./demo.db")
    milvus_uri: str = _env("MILVUS_URI", "http://localhost:19530")
    milvus_collection: str = _env("MILVUS_COLLECTION", "llm_demo_chunks")

    openai_api_key: str = _env("OPENAI_API_KEY")
    openai_model: str = _env("OPENAI_MODEL", "gpt-4.1-mini")

    anthropic_api_key: str = _env("ANTHROPIC_API_KEY")
    anthropic_model: str = _env("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

    gemini_api_key: str = _env("GEMINI_API_KEY")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-2.0-flash")

    dashscope_api_key: str = _env("DASHSCOPE_API_KEY")
    dashscope_model: str = _env("DASHSCOPE_MODEL", "qwen-plus")

    zai_api_key: str = _env("ZAI_API_KEY")
    zai_model: str = _env("ZAI_MODEL", "glm-4-flash")

    minimax_api_key: str = _env("MINIMAX_API_KEY")
    minimax_model: str = _env("MINIMAX_MODEL", "MiniMax-M2.7")
    minimax_base_url: str = _env("MINIMAX_BASE_URL", "https://api.minimax.chat/v1")

    @property
    def is_mock(self) -> bool:
        return self.demo_mode.lower() == "mock"


settings = Settings()

