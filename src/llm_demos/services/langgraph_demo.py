from __future__ import annotations

import re
from typing import TypedDict

from llm_demos.services.mcp_tools import call_tool


class AgentState(TypedDict):
    task: str
    plan: list[str]
    tool_name: str
    tool_args: dict[str, object]
    tool_result: dict[str, object]
    answer: str


def run_langgraph(task: str) -> dict[str, object]:
    try:
        from langgraph.graph import END, StateGraph

        graph = StateGraph(AgentState)

        def planner(state: AgentState) -> AgentState:
            state["plan"] = ["理解任务", "选择工具", "执行工具", "整理答案"]
            return state

        def choose_tool(state: AgentState) -> AgentState:
            expression = _extract_expression(state["task"])
            if expression:
                state["tool_name"] = "calculator"
                state["tool_args"] = {"expression": expression}
            else:
                state["tool_name"] = "now"
                state["tool_args"] = {}
            return state

        def execute_tool(state: AgentState) -> AgentState:
            state["tool_result"] = call_tool(state["tool_name"], state["tool_args"])
            return state

        def answer(state: AgentState) -> AgentState:
            state["answer"] = (
                f"多节点 agent 已完成：{state['plan']}。"
                f"调用工具 {state['tool_name']}，结果：{state['tool_result']}"
            )
            return state

        graph.add_node("planner", planner)
        graph.add_node("choose_tool", choose_tool)
        graph.add_node("execute_tool", execute_tool)
        graph.add_node("answer", answer)
        graph.set_entry_point("planner")
        graph.add_edge("planner", "choose_tool")
        graph.add_edge("choose_tool", "execute_tool")
        graph.add_edge("execute_tool", "answer")
        graph.add_edge("answer", END)
        compiled = graph.compile()
        result = compiled.invoke(
            {
                "task": task,
                "plan": [],
                "tool_name": "",
                "tool_args": {},
                "tool_result": {},
                "answer": "",
            }
        )
        return {"state": result, "used_langgraph": True, "nodes": ["planner", "choose_tool", "execute_tool", "answer"]}
    except Exception as exc:
        tool_result = call_tool("calculator", {"expression": "1+1"})
        return {
            "state": {"task": task, "tool_result": tool_result, "answer": str(tool_result)},
            "used_langgraph": False,
            "error": str(exc),
        }


def _extract_expression(task: str) -> str | None:
    match = re.search(r"[\d\s+\-*/().%]+", task)
    if match is None:
        return None
    expression = match.group(0).strip()
    return expression if any(operator in expression for operator in "+-*/%") else None
