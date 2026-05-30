from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from llm_demos.core.database import (
    add_chat_message,
    authenticate_user,
    create_note,
    delete_note,
    init_db,
    list_chat_messages,
    list_notes,
    register_user,
    usage_summary,
)
from llm_demos.core.python_basics import analyze_text
from llm_demos.core.security import check_prompt
from llm_demos.core.todos import todo_store
from llm_demos.providers.registry import chat
from llm_demos.schemas import (
    EvalRunRequest,
    EvalCompareRequest,
    ChatHistoryCreate,
    LLMChatRequest,
    LoginRequest,
    NoteIn,
    PromptRunRequest,
    RagIndexRequest,
    RagQueryRequest,
    TextRequest,
    TodoIn,
    ToolCallRequest,
)
from llm_demos.services.evals import compare_models, run_eval
from llm_demos.services.langchain_demo import run_langchain
from llm_demos.services.langgraph_demo import run_langgraph
from llm_demos.services.mcp_tools import call_tool, list_tools
from llm_demos.services.prompts import run_prompt
from llm_demos.services.rag import rag_service

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/python/analyze")
def python_analyze(request: TextRequest) -> dict[str, object]:
    return analyze_text(request.text)


@router.get("/api/todos")
def todos_list() -> list[dict[str, object]]:
    return todo_store.list()


@router.post("/api/todos")
def todos_create(request: TodoIn) -> dict[str, object]:
    return todo_store.create(request.title, request.done)


@router.patch("/api/todos/{todo_id}")
def todos_update(todo_id: int, request: TodoIn) -> dict[str, object]:
    item = todo_store.update(todo_id, request.title, request.done)
    if item is None:
        raise HTTPException(status_code=404, detail="Todo not found")
    return item


@router.delete("/api/todos/{todo_id}")
def todos_delete(todo_id: int) -> dict[str, object]:
    return {"deleted": todo_store.delete(todo_id), "id": todo_id}


@router.get("/api/notes")
def notes_list() -> list[dict[str, object]]:
    return list_notes()


@router.post("/api/notes")
def notes_create(request: NoteIn) -> dict[str, object]:
    return create_note(request.title, request.body)


@router.delete("/api/notes/{note_id}")
def notes_delete(note_id: int) -> dict[str, object]:
    return delete_note(note_id)


@router.post("/api/llm/chat")
async def llm_chat(request: LLMChatRequest) -> dict[str, object]:
    return (await chat(request)).model_dump()


@router.post("/api/llm/chat/stream")
async def llm_chat_stream(request: LLMChatRequest) -> StreamingResponse:
    async def events():
        result = await chat(request)
        for char in result.text:
            yield f"data: {char}\n\n"
            await asyncio.sleep(0.005)
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/api/prompts/run")
async def prompts_run(request: PromptRunRequest) -> dict[str, object]:
    return await run_prompt(request)


@router.post("/api/rag/index")
def rag_index(request: RagIndexRequest) -> dict[str, object]:
    return rag_service.index(request.documents)


@router.post("/api/rag/upload")
async def rag_upload(files: list[UploadFile] = File(...)) -> dict[str, object]:
    payload = [(file.filename, await file.read()) for file in files]
    return rag_service.index_uploaded_files(payload)


@router.post("/api/rag/query")
def rag_query(request: RagQueryRequest) -> dict[str, object]:
    return rag_service.query(request.question, request.top_k)


@router.post("/api/langchain/run")
def langchain_run(request: TextRequest) -> dict[str, object]:
    return run_langchain(request.text)


@router.post("/api/langgraph/run")
def langgraph_run(request: TextRequest) -> dict[str, object]:
    return run_langgraph(request.text)


@router.get("/api/mcp/tools")
def mcp_tools() -> list[dict[str, object]]:
    return list_tools()


@router.get("/api/mcp/market")
def mcp_market() -> dict[str, object]:
    tools = list_tools()
    return {
        "installed": tools,
        "featured": [
            {"name": "calculator", "category": "math", "installed": True},
            {"name": "now", "category": "time", "installed": True},
            {"name": "search_notes", "category": "knowledge", "installed": True},
            {"name": "web_search", "category": "research", "installed": False},
            {"name": "sql_runner", "category": "database", "installed": False},
        ],
    }


@router.post("/api/mcp/call")
def mcp_call(request: ToolCallRequest) -> dict[str, object]:
    try:
        return call_tool(request.name, request.arguments)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/evals/run")
async def evals_run(request: EvalRunRequest) -> dict[str, object]:
    return await run_eval(request)


@router.post("/api/evals/compare")
async def evals_compare(request: EvalCompareRequest) -> dict[str, object]:
    return await compare_models(request)


@router.post("/api/security/check")
def security_check(request: TextRequest) -> dict[str, object]:
    return check_prompt(request.text)


@router.post("/api/auth/register")
def auth_register(request: LoginRequest) -> dict[str, object]:
    try:
        return register_user(request.username, request.password)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/auth/login")
def auth_login(request: LoginRequest) -> dict[str, object]:
    user = authenticate_user(request.username, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return user


@router.get("/api/history/{user_id}")
def history_list(user_id: int, limit: int = 50) -> list[dict[str, object]]:
    return list_chat_messages(user_id, limit)


@router.post("/api/history")
def history_create(request: ChatHistoryCreate) -> dict[str, object]:
    return add_chat_message(request.user_id, request.provider, request.role, request.content)


@router.get("/api/monitoring/usage")
def monitoring_usage() -> dict[str, object]:
    return usage_summary()


def initialize() -> None:
    init_db()
