"""Policy gate: every tool call passes here.

SWITCH 2 (access_control):
  OFF -> everything allowed.
  ON  -> denied unless the user holds a grant matching server > tool > arguments.
Admins bypass grants. Approval patterns apply in both modes.

Tools from MCP servers a user added for themselves skip grants (the server and its
credentials are the user's own; `custom_mcp_servers.enabled` turns the feature off).
Approval patterns still apply to them, and `custom_mcp_servers.require_approval`
pauses every one of their calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import HarnessConfig
from harness.storage import Grant
from harness.tools import RegisteredTool


class Verdict(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    NEEDS_APPROVAL = "needs_approval"


@dataclass(frozen=True)
class GrantRule:
    server: str
    tool: str
    arg_rules: dict[str, list[str]]

    def covers_tool(self, t: RegisteredTool) -> bool:
        return self.server == t.server and fnmatchcase(t.name, self.tool)

    def allows(self, t: RegisteredTool, args: dict[str, Any]) -> bool:
        if not self.covers_tool(t):
            return False
        for arg, patterns in self.arg_rules.items():
            value = args.get(arg)
            if value is None or not any(fnmatchcase(str(value), p) for p in patterns):
                return False
        return True


class PolicyGate:
    def __init__(self, cfg: HarnessConfig, sessionmaker: async_sessionmaker[AsyncSession]):
        self.cfg = cfg
        self.sessionmaker = sessionmaker

    @property
    def enforcing(self) -> bool:
        return self.cfg.switches.access_control

    async def grants_for(self, user_id: UUID) -> list[GrantRule]:
        async with self.sessionmaker() as db:
            rows = await db.scalars(select(Grant).where(Grant.user_id == user_id))
            return [GrantRule(g.server, g.tool, g.arg_rules or {}) for g in rows]

    def visible(
        self, tools: list[RegisteredTool], grants: list[GrantRule], is_admin: bool
    ) -> list[RegisteredTool]:
        """Tools the model may see. Argument rules are checked later, at execution."""
        if not self.enforcing or is_admin:
            return tools
        return [t for t in tools if t.user_added or any(g.covers_tool(t) for g in grants)]

    def check(
        self,
        t: RegisteredTool,
        args: dict[str, Any],
        grants: list[GrantRule],
        is_admin: bool,
    ) -> Verdict:
        granted = is_admin or t.user_added or any(g.allows(t, args) for g in grants)
        if self.enforcing and not granted:
            return Verdict.DENY
        if any(fnmatchcase(t.id, p) for p in self.cfg.approval.require_for):
            return Verdict.NEEDS_APPROVAL
        if t.user_added and self.cfg.custom_mcp_servers.require_approval:
            return Verdict.NEEDS_APPROVAL
        return Verdict.ALLOW
