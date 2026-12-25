"""Tool registry: every tool, MCP or local, under one name format `server.tool`.

Model APIs only accept [a-zA-Z0-9_-] in tool names, so the model sees
`server__tool`; the canonical id `server.tool` is used everywhere else
(policy, approval patterns, audit log).

This registry holds the tools every user shares (local tools and shared catalog
servers), loaded once at startup. Per-user tools are resolved for each run by
`tools.mcp.McpTools`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool

SEP = "__"


@dataclass(frozen=True)
class RegisteredTool:
    server: str
    name: str
    tool: BaseTool  # .name is the model-facing name
    user_added: bool = False  # from a server the user added for themselves
    builtin: bool = False  # part of the harness and reads only the user's own data (skills)

    @property
    def id(self) -> str:
        return f"{self.server}.{self.name}"


def canonical_id(model_name: str) -> str:
    """`server__tool` -> `server.tool`. Server names never contain "__", so split on the
    first one. A name without it (a tool the model made up) is returned unchanged."""
    server, sep, name = model_name.partition(SEP)
    return f"{server}.{name}" if sep else model_name


def register(
    server: str, tool: BaseTool, *, user_added: bool = False, builtin: bool = False
) -> RegisteredTool:
    """Wrap a tool under its model-facing name `server__tool`."""
    name = tool.name
    tool = tool.model_copy(update={"name": f"{server}{SEP}{name}"})
    return RegisteredTool(
        server=server, name=name, tool=tool, user_added=user_added, builtin=builtin
    )


class ToolRegistry:
    def __init__(self) -> None:
        self._by_model_name: dict[str, RegisteredTool] = {}

    def add(self, server: str, tool: BaseTool) -> RegisteredTool:
        entry = register(server, tool)
        if entry.tool.name in self._by_model_name:
            raise ValueError(f"duplicate tool {entry.id}")
        self._by_model_name[entry.tool.name] = entry
        return entry

    def all(self) -> list[RegisteredTool]:
        return list(self._by_model_name.values())

    def by_model_name(self, model_name: str) -> RegisteredTool | None:
        return self._by_model_name.get(model_name)

    async def load_mcp(self, servers: dict[str, dict[str, Any]]) -> None:
        """Load tools from shared MCP servers (connection dicts). A failing server is skipped."""
        from harness.tools.mcp import load_server_tools

        for server, connection in servers.items():
            try:
                tools = await load_server_tools(server, connection)
            except Exception as exc:  # noqa: BLE001
                import logging

                logging.getLogger(__name__).warning("MCP server %s unavailable: %s", server, exc)
                continue
            for tool in tools:
                self.add(server, tool)

    def load_local(self) -> None:
        from harness.tools.local import LOCAL_TOOLS

        for tool in LOCAL_TOOLS:
            self.add("local", tool)
