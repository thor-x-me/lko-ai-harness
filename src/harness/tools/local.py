"""Local tools: adding one is one decorated Python function.

They appear to the policy gate as `local.<function_name>`.
"""

from __future__ import annotations

from datetime import UTC, datetime

from langchain_core.tools import BaseTool, tool

LOCAL_TOOLS: list[BaseTool] = []


def local_tool(fn):
    """Register a function as a local tool. Its docstring is the tool description."""
    t = tool(fn)
    LOCAL_TOOLS.append(t)
    return t


@local_tool
def current_time() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat()
