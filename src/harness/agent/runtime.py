"""Runs the graph for an identity and session; shared by the API and the CLI."""

from __future__ import annotations

import asyncio
import weakref
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from harness.agent.graph import AgentContext
from harness.identity import Identity
from harness.policy import PolicyGate
from harness.tools import RegisteredTool


@dataclass
class RunResult:
    messages: list[BaseMessage]
    pending_approval: list[dict[str, Any]]  # set when the run paused for a human

    @property
    def reply(self) -> str:
        """The latest model text of this turn; "" if there is none yet (e.g. paused).

        `messages` is the whole conversation, so stop at the user's message: an older
        turn's answer must not be shown as this turn's reply.
        """
        for msg in reversed(self.messages):
            if msg.type == "human":
                break
            if msg.type == "ai" and msg.content:
                return msg.text if hasattr(msg, "text") else str(msg.content)
        return ""


class ToolSource(Protocol):
    async def tools_for(self, user_id: UUID) -> list[RegisteredTool]: ...


class SessionBusy(Exception):
    """A run is already in progress for this session."""


class ApprovalPending(Exception):
    """The session is paused on a tool call; answer it before sending a new message."""

    def __init__(self, pending: list[dict[str, Any]]):
        super().__init__("an approval is pending for this session")
        self.pending = pending


class NothingPending(Exception):
    """An approval answer arrived, but the session is not waiting for one."""


class StepLimitReached(Exception):
    """The run used up `agent.max_steps` model turns without finishing."""


class AgentRuntime:
    def __init__(self, graph: Any, gate: PolicyGate, tools: ToolSource, max_steps: int):
        self.graph = graph
        self.gate = gate
        self.tools = tools
        self.max_steps = max_steps
        # One run per session at a time: two runs on one thread would read the same
        # checkpoint and lose or fork messages. Locks vanish once no run holds them.
        # In-process only, so with several workers, route a session to one worker.
        self._locks: weakref.WeakValueDictionary[UUID, asyncio.Lock] = weakref.WeakValueDictionary()

    async def _context(self, who: Identity, session_id: UUID) -> AgentContext:
        grants = await self.gate.grants_for(who.user_id) if self.gate.enforcing else []
        tools = await self.tools.tools_for(who.user_id)
        return AgentContext(
            user_id=who.user_id,
            session_id=session_id,
            is_admin=who.is_admin,
            grants=grants,
            tools={t.tool.name: t for t in tools},
        )

    def _config(self, session_id: UUID) -> dict[str, Any]:
        # Each agent -> approve -> tools round trip is 3 steps.
        return {
            "configurable": {"thread_id": str(session_id)},
            "recursion_limit": self.max_steps * 3,
        }

    async def pending_approval(self, session_id: UUID) -> list[dict[str, Any]]:
        """The tool calls this session is paused on, if any."""
        state = await self.graph.aget_state(self._config(session_id))
        return [i.value for i in state.interrupts]

    async def _run(
        self, payload: Any, who: Identity, session_id: UUID, *, resuming: bool
    ) -> RunResult:
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            raise SessionBusy(str(session_id))
        async with lock:
            # Checked under the lock, so a concurrent run can't change the answer.
            pending = await self.pending_approval(session_id)
            if pending and not resuming:
                # A new message now would leave the paused tool calls unanswered.
                raise ApprovalPending(pending)
            if resuming and not pending:
                raise NothingPending(str(session_id))
            try:
                out = await self.graph.ainvoke(
                    payload,
                    config=self._config(session_id),
                    context=await self._context(who, session_id),
                )
            except GraphRecursionError as exc:
                # The session stays usable: the agent node closes unanswered tool calls.
                raise StepLimitReached(str(session_id)) from exc
        pending = [i.value for i in out.get("__interrupt__", [])]
        return RunResult(messages=out.get("messages", []), pending_approval=pending)

    async def send(self, who: Identity, session_id: UUID, text: str) -> RunResult:
        return await self._run({"messages": [HumanMessage(text)]}, who, session_id, resuming=False)

    async def resume(self, who: Identity, session_id: UUID, approved: bool) -> RunResult:
        return await self._run(
            Command(resume={"approved": approved}), who, session_id, resuming=True
        )
