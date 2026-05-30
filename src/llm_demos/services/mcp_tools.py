from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone
from typing import Any, Callable

from llm_demos.core.database import list_notes


def calculator(expression: str) -> dict[str, object]:
    result = _safe_eval(expression)
    return {"expression": expression, "result": result}


def _safe_eval(expression: str) -> float:
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Only simple arithmetic expressions are allowed.")

    if len(expression) > 128:
        raise ValueError("Expression is too long.")
    return visit(ast.parse(expression, mode="eval"))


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
        "schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
        "handler": calculator,
    },
    "now": {"description": "Return current UTC time.", "schema": {"type": "object", "properties": {}}, "handler": now},
    "search_notes": {
        "description": "Search notes in PostgreSQL by keyword.",
        "schema": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]},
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
