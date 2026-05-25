from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from llm_demos.core.database import list_notes


def calculator(expression: str) -> dict[str, object]:
    allowed = set("0123456789+-*/(). %")
    if any(char not in allowed for char in expression):
        raise ValueError("Only simple arithmetic expressions are allowed.")
    return {"expression": expression, "result": eval(expression, {"__builtins__": {}}, {})}


def now() -> dict[str, str]:
    return {"utc": datetime.now(timezone.utc).isoformat()}


def search_notes(keyword: str) -> dict[str, Any]:
    keyword_lower = keyword.lower()
    matches = [
        note
        for note in list_notes()
        if keyword_lower in str(note["title"]).lower() or keyword_lower in str(note["body"]).lower()
    ]
    return {"matches": matches}


TOOLS: dict[str, dict[str, Any]] = {
    "calculator": {
        "description": "Evaluate a simple arithmetic expression.",
        "schema": {"expression": "str"},
        "handler": calculator,
    },
    "now": {"description": "Return current UTC time.", "schema": {}, "handler": now},
    "search_notes": {
        "description": "Search notes in PostgreSQL by keyword.",
        "schema": {"keyword": "str"},
        "handler": search_notes,
    },
}


def list_tools() -> list[dict[str, Any]]:
    return [
        {"name": name, "description": item["description"], "schema": item["schema"]}
        for name, item in TOOLS.items()
    ]


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name not in TOOLS:
        raise KeyError(f"Unknown tool: {name}")
    handler: Callable[..., dict[str, Any]] = TOOLS[name]["handler"]
    return handler(**arguments)

