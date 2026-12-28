"""Runs the graph for an identity and session; used by the API."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from harness.agent.events import Event, classify_error, error_event
from harness.agent.graph import AgentContext
from harness.agent.leases import RunLeases
from harness.identity import Identity
from harness.llm import ModelChoices
from harness.policy import PolicyGate
from harness.skills import Skill, skill_tool
from harness.tools import RegisteredTool, canonical_id


@dataclass
class RunResult:
    messages: list[BaseMessage]
    pending_approval: list[dict[str, Any]]  # set when the run paused for a human
    model: str | None = None  # the model id this run used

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


@dataclass
class HistoryPage:
    """Some turns of a saved conversation (see AgentRuntime.history).

    before: cursor for the next older page (the first message id of this page's oldest
    turn), or None when this page reaches the start of the conversation.
    pending: approvals the session waits on, whichever page this is."""

    status: str  # running, paused or idle
    items: list[Event]
    pending: list[dict[str, Any]]
    before: str | None


class UnknownCursor(ValueError):
    """A history cursor that isn't the start of a turn in this conversation."""


class ToolSource(Protocol):
    async def tools_for(self, user_id: UUID, *, own_servers: bool) -> list[RegisteredTool]: ...


class SkillSource(Protocol):
    async def skills_for(self, user_id: UUID) -> dict[str, Skill]: ...


class KeySource(Protocol):
    async def keys_for(self, user_id: UUID) -> dict[str, str]: ...


class MissingApiKey(Exception):
    """The run's model needs the user's own API key for its provider, and they have none."""

    def __init__(self, provider: str):
        super().__init__(f"no API key for {provider}")
        self.provider = provider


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
    def __init__(
        self,
        graph: Any,
        gate: PolicyGate,
        tools: ToolSource,
        max_steps: int,
        skills: SkillSource | None = None,
        models: ModelChoices | None = None,
        keys: KeySource | None = None,
        leases: RunLeases | None = None,
    ):
        self.skills = skills
        self.leases = leases
        self.models = models
        self.keys = keys
        self.graph = graph
        self.gate = gate
        self.tools = tools
        self.max_steps = max_steps
        # One run per session at a time: two runs on one thread would read the same
        # checkpoint and lose or fork messages. The lock covers this worker; `leases`
        # (agent/leases.py) covers every worker. Locks vanish once no run holds them.
        self._locks: weakref.WeakValueDictionary[UUID, asyncio.Lock] = weakref.WeakValueDictionary()

    async def _context(
        self, who: Identity, session_id: UUID, session_model: str | None = None
    ) -> AgentContext:
        grants = await self.gate.grants_for(who.user_id) if self.gate.enforcing else []
        # The session's choice, else the user's, else the default.
        model = self.models.resolve(session_model, who.model) if self.models else None
        api_keys = await self.keys.keys_for(who.user_id) if self.keys else {}
        if model and self.models and (provider := self.models.missing_key(model, api_keys)):
            raise MissingApiKey(provider)
        own_servers = self.gate.own_servers_allowed(who.is_admin, who.can_add_mcp_servers)
        tools = await self.tools.tools_for(who.user_id, own_servers=own_servers)
        skills = await self.skills.skills_for(who.user_id) if self.skills else {}
        if skills:
            tools = [*tools, skill_tool(skills)]
        return AgentContext(
            user_id=who.user_id,
            session_id=session_id,
            is_admin=who.is_admin,
            model=model,
            api_keys=api_keys,
            own_servers=own_servers,
            skills=skills,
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

    async def is_running(self, session_id: UUID) -> bool:
        """A run is going on this session, on this worker or (with leases) any."""
        lock = self._locks.get(session_id)
        if lock is not None and lock.locked():
            return True
        return await self.leases.held(session_id) if self.leases else False

    async def history(
        self, session_id: UUID, *, turns: int | None = None, before: str | None = None
    ) -> HistoryPage:
        """The saved conversation as events, newest `turns` turns first in time order.

        A turn is a user message and everything up to the next one, so a page never
        splits a tool call from its result. `before` (a previous page's cursor) pages
        back from there; None means the newest turns. turns=None: all of them.

        Items use the stream's shapes, whole instead of as deltas: user_message,
        thinking, text, tool_call, tool_result, and approval_required at the end of the
        newest page when the session is paused. A run in progress shows what it has
        saved so far (each finished step). Raises UnknownCursor for a bad `before`.
        """
        state = await self.graph.aget_state(self._config(session_id))
        messages: list[BaseMessage] = state.values.get("messages", [])
        end = len(messages)
        if before is not None:
            end = next(
                (
                    i
                    for i, m in enumerate(messages)
                    if m.id == before and isinstance(m, HumanMessage)
                ),
                -1,
            )
            if end < 0:
                raise UnknownCursor(before)
        starts = [i for i, m in enumerate(messages[:end]) if isinstance(m, HumanMessage)]
        start = 0 if turns is None or len(starts) <= turns else starts[-turns]

        items: list[Event] = []
        for msg in messages[start:end]:
            items.extend(_history_events(msg))
        pending = [i.value for i in state.interrupts]
        if before is None:
            items.extend(Event("approval_required", p) for p in pending)
        running = await self.is_running(session_id)
        status = "running" if running else "paused" if pending else "idle"
        return HistoryPage(
            status=status,
            items=items,
            pending=pending,
            before=messages[start].id if start > 0 else None,
        )

    @asynccontextmanager
    async def _session_run(self, session_id: UUID, *, resuming: bool) -> AsyncIterator[None]:
        """Hold the session's run lock and check it is in the right state to run."""
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            raise SessionBusy(str(session_id))
        async with lock:
            lease = await self.leases.acquire(session_id) if self.leases else None
            if self.leases and lease is None:
                raise SessionBusy(str(session_id))  # running on another worker
            try:
                # Checked under the lock, so a concurrent run can't change the answer.
                pending = await self.pending_approval(session_id)
                if pending and not resuming:
                    # A new message now would leave the paused tool calls unanswered.
                    raise ApprovalPending(pending)
                if resuming and not pending:
                    raise NothingPending(str(session_id))
                yield
            finally:
                if lease is not None:
                    await lease.release()

    async def _run(
        self,
        payload: Any,
        who: Identity,
        session_id: UUID,
        *,
        resuming: bool,
        model: str | None = None,
    ) -> RunResult:
        async with self._session_run(session_id, resuming=resuming):
            ctx = await self._context(who, session_id, model)
            try:
                out = await self.graph.ainvoke(
                    payload, config=self._config(session_id), context=ctx
                )
            except GraphRecursionError as exc:
                # The session stays usable: the agent node closes unanswered tool calls.
                raise StepLimitReached(str(session_id)) from exc
        pending = [i.value for i in out.get("__interrupt__", [])]
        return RunResult(
            messages=out.get("messages", []), pending_approval=pending, model=ctx.model
        )

    # `model` is the session's chosen model id (AgentSession.model), if any.

    async def send(
        self, who: Identity, session_id: UUID, text: str, *, model: str | None = None
    ) -> RunResult:
        payload = {"messages": [HumanMessage(text)]}
        return await self._run(payload, who, session_id, resuming=False, model=model)

    async def resume(
        self, who: Identity, session_id: UUID, approved: bool, *, model: str | None = None
    ) -> RunResult:
        payload = Command(resume={"approved": approved})
        return await self._run(payload, who, session_id, resuming=True, model=model)

    # --- Streaming ------------------------------------------------------------------
    # Same runs as send/resume, as typed events (see agent/events.py). Refusals
    # (SessionBusy, ApprovalPending, NothingPending) raise before the first event,
    # so a caller can turn them into an HTTP error; anything after `run_started`
    # arrives as an `error` event instead. Closing the iterator cancels the run.

    def stream(
        self, who: Identity, session_id: UUID, text: str, *, model: str | None = None
    ) -> AsyncIterator[Event]:
        payload = {"messages": [HumanMessage(text)]}
        return self._stream(payload, who, session_id, resuming=False, model=model)

    def stream_resume(
        self, who: Identity, session_id: UUID, approved: bool, *, model: str | None = None
    ) -> AsyncIterator[Event]:
        payload = Command(resume={"approved": approved})
        return self._stream(payload, who, session_id, resuming=True, model=model)

    async def _stream(
        self,
        payload: Any,
        who: Identity,
        session_id: UUID,
        *,
        resuming: bool,
        model: str | None = None,
    ) -> AsyncIterator[Event]:
        async with self._session_run(session_id, resuming=resuming):
            ctx = await self._context(who, session_id, model)
            config = self._config(session_id)
            yield Event("run_started", {"session_id": str(session_id), "model": ctx.model})

            usage = {"input_tokens": 0, "output_tokens": 0}
            paused: list[dict[str, Any]] = []
            try:
                async for mode, item in self.graph.astream(
                    payload, config=config, context=ctx, stream_mode=["messages", "updates"]
                ):
                    if mode == "messages":
                        for event in _deltas(*item):
                            yield event
                        continue
                    for node, update in item.items():
                        if node == "__interrupt__":
                            for interrupt in update:
                                paused.append(interrupt.value)
                                yield Event("approval_required", interrupt.value)
                        elif isinstance(update, dict):
                            for msg in update.get("messages", []):
                                for event in _step_events(msg, usage):
                                    yield event
            except GraphRecursionError:
                yield error_event("step_limit", "send another message to continue")
                return
            except Exception as exc:  # noqa: BLE001 - reported to the client as an event
                yield classify_error(exc)
                return

            state = await self.graph.aget_state(config)
            reply = RunResult(state.values.get("messages", []), paused).reply
            yield Event(
                "done",
                {
                    "status": "paused" if paused else "completed",
                    "reply": reply,
                    "usage": usage,
                    "model": ctx.model,
                },
            )


def _deltas(msg: BaseMessage, meta: dict[str, Any]) -> list[Event]:
    """Text and reasoning from the model as it streams. Tool calls are reported whole,
    from the step's update, because streamed tool-call arguments arrive in fragments."""
    if meta.get("langgraph_node") != "agent" or not isinstance(msg, AIMessage):
        return []
    events = []
    for block in msg.content_blocks:
        kind = block.get("type")
        if kind == "text" and block.get("text"):
            events.append(Event("text_delta", {"text": block["text"]}))
        elif kind == "reasoning" and block.get("reasoning"):
            events.append(Event("thinking_delta", {"text": block["reasoning"]}))
    return events


def _history_events(msg: BaseMessage) -> list[Event]:
    if isinstance(msg, HumanMessage):
        return [Event("user_message", {"text": msg.text})]
    events = []
    if isinstance(msg, AIMessage):
        for block in msg.content_blocks:
            kind = block.get("type")
            if kind == "reasoning" and block.get("reasoning"):
                events.append(Event("thinking", {"text": block["reasoning"]}))
            elif kind == "text" and block.get("text"):
                events.append(Event("text", {"text": block["text"]}))
    return events + _step_events(msg)


def _step_events(msg: BaseMessage, usage: dict[str, int] | None = None) -> list[Event]:
    """Tool calls from a finished model turn, and results from the tools step."""
    if isinstance(msg, AIMessage):
        for key in usage or {}:
            usage[key] += (msg.usage_metadata or {}).get(key, 0)
        return [
            Event(
                "tool_call",
                {
                    "tool_call_id": c["id"],
                    "tool": canonical_id(c["name"]),
                    "args": c["args"],
                },
            )
            for c in msg.tool_calls
        ]
    if isinstance(msg, ToolMessage):
        return [
            Event(
                "tool_result",
                {
                    "tool_call_id": msg.tool_call_id,
                    "tool": canonical_id(msg.name or ""),
                    "status": msg.status,
                    "content": msg.text,
                },
            )
        ]
    return []
