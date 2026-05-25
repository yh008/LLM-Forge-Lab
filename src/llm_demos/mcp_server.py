from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from llm_demos.services.mcp_tools import calculator, now, search_notes

mcp = FastMCP("llm-demos")


@mcp.tool()
def calculator_tool(expression: str) -> dict[str, object]:
    return calculator(expression)


@mcp.tool()
def now_tool() -> dict[str, str]:
    return now()


@mcp.tool()
def search_notes_tool(keyword: str) -> dict[str, object]:
    return search_notes(keyword)


if __name__ == "__main__":
    mcp.run()

