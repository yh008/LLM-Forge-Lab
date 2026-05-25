from __future__ import annotations

from typing import TypedDict

from llm_demos.services.mcp_tools import call_tool


class AgentState(TypedDict):
    task: str
    tool_result: dict[str, object]
    answer: str


def run_langgraph(task: str) -> dict[str, object]:
    try:
        from langgraph.graph import END, StateGraph

        graph = StateGraph(AgentState)

        def choose_tool(state: AgentState) -> AgentState:
            expression = "1+1"
            for token in state["task"].split():
                if any(op in token for op in ["+", "-", "*", "/"]):
                    expression = token
                    break
            state["tool_result"] = call_tool("calculator", {"expression": expression})
            return state

        def answer(state: AgentState) -> AgentState:
            state["answer"] = f"LangGraph 调用了 MCP 风格工具，结果：{state['tool_result']}"
            return state

        graph.add_node("choose_tool", choose_tool)
        graph.add_node("answer", answer)
        graph.set_entry_point("choose_tool")
        graph.add_edge("choose_tool", "answer")
        graph.add_edge("answer", END)
        compiled = graph.compile()
        result = compiled.invoke({"task": task, "tool_result": {}, "answer": ""})
        return {"state": result, "used_langgraph": True}
    except Exception as exc:
        tool_result = call_tool("calculator", {"expression": "1+1"})
        return {
            "state": {"task": task, "tool_result": tool_result, "answer": str(tool_result)},
            "used_langgraph": False,
            "error": str(exc),
        }

