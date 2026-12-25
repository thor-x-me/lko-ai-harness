"""Policy gate: every tool call passes here.

SWITCH 2 (access_control):
  OFF -> everything allowed.
  ON  -> denied unless the user holds a grant matching server > tool > arguments.
Admins bypass grants. Approval patterns apply in both modes.

Users' own MCP servers: `own_servers_allowed` decides who may add and use them.
`custom_mcp_servers.enabled` off: nobody. Otherwise, with access_control off:
everyone; on: admins and users with `can_add_mcp_servers`. Tools from a user's own
servers skip grants (the server and its credentials are theirs), but are denied
outright when the user isn't allowed own servers, so revoking the permission
switches off servers already added. Approval patterns still apply to them, and
`custom_mcp_servers.require_approval` pauses every one of their calls.

Builtin tools (`RegisteredTool.builtin`, e.g. `skills.load_skill`) skip grants: they
read only the user's own data. Approval patterns still apply to them.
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

    def own_servers_allowed(self, is_admin: bool, can_add_mcp_servers: bool) -> bool:
        """May this user add MCP servers for themselves, and use the ones they added?"""
        if not self.cfg.custom_mcp_servers.enabled:
            return False
        return not self.enforcing or is_admin or can_add_mcp_servers

    async def grants_for(self, user_id: UUID) -> list[GrantRule]:
        async with self.sessionmaker() as db:
            rows = await db.scalars(select(Grant).where(Grant.user_id == user_id))
            return [GrantRule(g.server, g.tool, g.arg_rules or {}) for g in rows]

    def visible(
        self,
        tools: list[RegisteredTool],
        grants: list[GrantRule],
        is_admin: bool,
        *,
        own_servers: bool = False,
    ) -> list[RegisteredTool]:
        """Tools the model may see. Argument rules are checked later, at execution.

        own_servers: the result of `own_servers_allowed` for this user.
        """
        tools = [t for t in tools if own_servers or not t.user_added]
        if not self.enforcing or is_admin:
            return tools
        return [
            t for t in tools if t.builtin or t.user_added or any(g.covers_tool(t) for g in grants)
        ]

    def check(
        self,
        t: RegisteredTool,
        args: dict[str, Any],
        grants: list[GrantRule],
        is_admin: bool,
        *,
        own_servers: bool = False,
    ) -> Verdict:
        if t.user_added and not own_servers:
            return Verdict.DENY
        granted = is_admin or t.builtin or t.user_added or any(g.allows(t, args) for g in grants)
        if self.enforcing and not granted:
            return Verdict.DENY
        if any(fnmatchcase(t.id, p) for p in self.cfg.approval.require_for):
            return Verdict.NEEDS_APPROVAL
        if t.user_added and self.cfg.custom_mcp_servers.require_approval:
            return Verdict.NEEDS_APPROVAL
        return Verdict.ALLOW
