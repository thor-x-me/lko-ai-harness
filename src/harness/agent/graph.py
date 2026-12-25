"""Agent loop (LangGraph): plan, call tools, repeat.

    START -> agent --(tool calls?)--> approve -> tools -> agent ... -> END

- Each run carries its own tool set in `AgentContext.tools` (shared tools plus the
  user's own MCP servers), resolved by `tools.mcp.McpTools`.
- `agent` binds only the tools the policy gate lets this user see.
- `approve` asks a human about each risky call, one `interrupt()` at a time, and
  stores the answers. It has no side effects, because LangGraph re-runs a node from
  the top on resume; asking inside `tools` would re-run the calls that already ran.
- `tools` re-checks every call at execution (grants + argument rules), applies the
  stored approvals, and writes the audit log.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import AgentConfig
from harness.llm import ModelRouter
from harness.policy import GrantRule, PolicyGate, Verdict
from harness.skills import Skill, skills_prompt
from harness.storage import AuditLog, Usage
from harness.tools import RegisteredTool, ToolRegistry


@dataclass
class AgentContext:
    """Per-run context, passed with every invoke/resume (not checkpointed)."""

    user_id: UUID
    session_id: UUID
    is_admin: bool
    model: str | None = None  # model id for this run; None = the router's default
    # provider -> the user's own API key (harness/keys.py). Kept out of repr.
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    own_servers: bool = False  # PolicyGate.own_servers_allowed for this user
    grants: list[GrantRule] = field(default_factory=list)
    tools: dict[str, RegisteredTool] = field(default_factory=dict)  # by model-facing name
    skills: dict[str, Skill] = field(default_factory=dict)  # by name; listed in the prompt


class AgentState(MessagesState):
    # tool_call_id -> the human's answer, for the tool calls of the latest model turn.
    approvals: dict[str, bool]


NOT_RUN = "this tool call was not run: the run stopped before it finished"


def _tool_error(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call["id"], name=call["name"], status="error")


def close_tool_calls(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Give every tool call a result, so the history is one the providers accept.

    A run that stopped between the model asking for tools and the tools answering
    (step limit, crash) leaves calls with no ToolMessage. Providers reject such a
    history, so without this every later message in the session would fail.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out: list[BaseMessage] = []
    for msg in messages:
        out.append(msg)
        if isinstance(msg, AIMessage):
            out.extend(_tool_error(c, NOT_RUN) for c in msg.tool_calls if c["id"] not in answered)
    return out


def build_graph(
    *,
    router: ModelRouter,
    registry: ToolRegistry,
    gate: PolicyGate,
    sessionmaker: async_sessionmaker[AsyncSession],
    agent_cfg: AgentConfig,
    checkpointer: Any,
):
    async def audit(ctx: AgentContext, tool: str, decision: str, detail: dict[str, Any]) -> None:
        async with sessionmaker() as db:
            db.add(
                AuditLog(
                    user_id=ctx.user_id,
                    session_id=ctx.session_id,
                    event="tool_call",
                    tool=tool,
                    decision=decision,
                    detail=detail,
                )
            )
            await db.commit()

    async def agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        ctx = runtime.context
        visible = gate.visible(
            list(ctx.tools.values()), ctx.grants, ctx.is_admin, own_servers=ctx.own_servers
        )
        model = router.with_tools([t.tool for t in visible], ctx.model, keys=ctx.api_keys)
        history = close_tool_calls(state["messages"])
        system = SystemMessage(agent_cfg.system_prompt + skills_prompt(ctx.skills))
        reply: AIMessage = await model.ainvoke([system, *history])

        usage = reply.usage_metadata or {}
        model_id = ctx.model or router.primary_id
        # api_keys only holds providers that accept users' keys, so this is "billed to
        # the user". If the fallback answered, it reflects the chosen model, not that one.
        own_key = model_id.partition("/")[0] in ctx.api_keys
        async with sessionmaker() as db:
            db.add(
                Usage(
                    user_id=ctx.user_id,
                    session_id=ctx.session_id,
                    model=reply.response_metadata.get("model_name", model_id),
                    own_key=own_key,
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    cost_usd=router.cost(
                        model_id, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                    ),
                )
            )
            await db.commit()
        return {"messages": [reply]}

    async def approve(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        """Ask about each call that needs approval, one at a time.

        On resume this node runs again from the top: the interrupts already answered
        return their answers in order, and the next unanswered one pauses the run.
        """
        ctx = runtime.context
        last = state["messages"][-1]
        approvals: dict[str, bool] = {}
        for call in getattr(last, "tool_calls", []):
            entry = ctx.tools.get(call["name"])
            if entry is None:
                continue
            args = call.get("args") or {}
            verdict = gate.check(entry, args, ctx.grants, ctx.is_admin, own_servers=ctx.own_servers)
            if verdict is Verdict.NEEDS_APPROVAL:
                answer = interrupt({"tool": entry.id, "args": args, "tool_call_id": call["id"]})
                approvals[call["id"]] = answer is True or (
                    isinstance(answer, dict) and bool(answer.get("approved"))
                )
        return {"approvals": approvals}

    async def guarded(request, execute):
        ctx: AgentContext = request.runtime.context
        call = request.tool_call
        entry = ctx.tools.get(call["name"])
        if entry is None:
            return _tool_error(call, f"unknown tool {call['name']}")

        args = call.get("args") or {}
        verdict = gate.check(entry, args, ctx.grants, ctx.is_admin, own_servers=ctx.own_servers)
        if verdict is Verdict.DENY:
            await audit(ctx, entry.id, "denied", {"args": args})
            return _tool_error(
                call, f"{entry.id} is not permitted for this user with these arguments"
            )

        decision = "allowed"
        if verdict is Verdict.NEEDS_APPROVAL:
            # Decided in `approve`. No answer on record counts as a no.
            approved = (request.state.get("approvals") or {}).get(call["id"], False)
            if not approved:
                await audit(ctx, entry.id, "rejected", {"args": args})
                return _tool_error(call, f"a human rejected the call to {entry.id}")
            decision = "approved"

        # The tool may be per-user and unknown to ToolNode, so hand it over explicitly.
        result = await execute(request.override(tool=entry.tool))
        await audit(ctx, entry.id, decision, {"args": args})
        return result

    tools = ToolNode(
        [t.tool for t in registry.all()],  # shared tools; per-user ones arrive via override
        awrap_tool_call=guarded,
        handle_tool_errors=True,
    )

    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("agent", agent)
    graph.add_node("approve", approve)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "approve", END: END})
    graph.add_edge("approve", "tools")
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
