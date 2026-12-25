"""Agent loop (LangGraph): plan, call tools, repeat.

    START -> agent --(tool calls?)--> tools -> agent ... -> END

- Each run carries its own tool set in `AgentContext.tools` (shared tools plus the
  user's own MCP servers), resolved by `tools.mcp.McpTools`.
- `agent` binds only the tools the policy gate lets this user see.
- `tools` re-checks every call at execution (grants + argument rules),
  pauses for human approval on risky tools, and writes the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import AgentConfig
from harness.llm import ModelRouter
from harness.policy import GrantRule, PolicyGate, Verdict
from harness.storage import AuditLog, Usage
from harness.tools import RegisteredTool, ToolRegistry


@dataclass
class AgentContext:
    """Per-run context, passed with every invoke/resume (not checkpointed)."""

    user_id: UUID
    session_id: UUID
    is_admin: bool
    grants: list[GrantRule] = field(default_factory=list)
    tools: dict[str, RegisteredTool] = field(default_factory=dict)  # by model-facing name


def _tool_error(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call["id"], name=call["name"], status="error")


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

    async def agent(state: MessagesState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        ctx = runtime.context
        visible = gate.visible(list(ctx.tools.values()), ctx.grants, ctx.is_admin)
        model = router.with_tools([t.tool for t in visible])
        reply: AIMessage = await model.ainvoke(
            [SystemMessage(agent_cfg.system_prompt), *state["messages"]]
        )

        usage = reply.usage_metadata or {}
        model_id = router.primary_id
        async with sessionmaker() as db:
            db.add(
                Usage(
                    user_id=ctx.user_id,
                    session_id=ctx.session_id,
                    model=reply.response_metadata.get("model_name", model_id),
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    cost_usd=router.cost(
                        model_id, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                    ),
                )
            )
            await db.commit()
        return {"messages": [reply]}

    async def guarded(request, execute):
        ctx: AgentContext = request.runtime.context
        call = request.tool_call
        entry = ctx.tools.get(call["name"])
        if entry is None:
            return _tool_error(call, f"unknown tool {call['name']}")

        args = call.get("args") or {}
        verdict = gate.check(entry, args, ctx.grants, ctx.is_admin)
        if verdict is Verdict.DENY:
            await audit(ctx, entry.id, "denied", {"args": args})
            return _tool_error(
                call, f"{entry.id} is not permitted for this user with these arguments"
            )

        decision = "allowed"
        if verdict is Verdict.NEEDS_APPROVAL:
            answer = interrupt({"tool": entry.id, "args": args, "tool_call_id": call["id"]})
            approved = answer is True or (isinstance(answer, dict) and answer.get("approved"))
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

    graph = StateGraph(MessagesState, context_schema=AgentContext)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
