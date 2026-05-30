from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ProviderName = Literal["mock", "openai", "claude", "gemini", "tongyi", "zhipu", "minimax"]


class LLMChatRequest(BaseModel):
    provider: ProviderName = "mock"
    message: str
    system: str = "You are a helpful assistant."
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False
    user_id: int | None = None


class LLMChatResponse(BaseModel):
    provider: str
    model: str
    text: str
    usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int
    mocked: bool
    error: str | None = None


class TextRequest(BaseModel):
    text: str


class PythonAnalyzeResponse(BaseModel):
    chars: int
    words: int
    unique_words: int
    top_words: list[tuple[str, int]]
    json_preview: dict[str, Any]


class TodoIn(BaseModel):
    title: str
    done: bool = False


class TodoOut(TodoIn):
    id: int


class NoteIn(BaseModel):
    title: str
    body: str


class NoteOut(NoteIn):
    id: int


class PromptRunRequest(BaseModel):
    task: str
    style: Literal["direct", "role", "few_shot", "json"] = "direct"


class RagIndexRequest(BaseModel):
    documents: list[str] | None = None


class RagQueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=8)


class RagQueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    used_milvus: bool


class ToolCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class EvalRunRequest(BaseModel):
    provider: ProviderName = "mock"
    sample_limit: int = Field(default=3, ge=1, le=10)


class EvalCompareRequest(BaseModel):
    providers: list[ProviderName] = Field(default_factory=lambda: ["mock"])
    sample_limit: int = Field(default=3, ge=1, le=10)


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=6, max_length=128)


class ChatHistoryCreate(BaseModel):
    user_id: int
    provider: str = "mock"
    role: Literal["user", "assistant", "system"]
    content: str
