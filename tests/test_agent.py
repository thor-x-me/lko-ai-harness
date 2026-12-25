"""End-to-end agent loop against the dev Postgres (docker compose up), with a scripted model."""

import uuid

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from harness.agent import AgentRuntime, build_graph
from harness.config import AgentConfig, HarnessConfig
from harness.db import SessionLocal
from harness.identity import Identity
from harness.policy import PolicyGate
from harness.storage import AgentSession, AuditLog, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools

MERGED: list[str] = []


@tool
def merge_pull_request(repo: str, number: int) -> str:
    """Merge a pull request."""
    MERGED.append(f"{repo}#{number}")
    return "merged"


@tool
def get_repo(repo: str) -> str:
    """Describe a repository."""
    return f"{repo}: 42 stars"


class ScriptedRouter:
    """Stands in for ModelRouter: replies with the next scripted message."""

    primary_id = "fake/model"

    def __init__(self, script: list[AIMessage]):
        self.script = list(script)
        self.seen_tools: list[list[str]] = []

    def with_tools(self, tools):
        self.seen_tools.append([t.name for t in tools])
        return RunnableLambda(lambda _msgs: self.script.pop(0))

    def cost(self, *_):
        return 0.0


def call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex}])


@pytest.fixture
async def user():
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}", is_admin=False)
        db.add(u)
        await db.commit()
        s = AgentSession(user_id=u.id)
        db.add(s)
        await db.commit()
    yield Identity(user_id=u.id, username=u.username, is_admin=False), s.id
    async with SessionLocal() as db:
        await db.execute(delete(AuditLog).where(AuditLog.user_id == u.id))
        await db.execute(delete(User).where(User.id == u.id))
        await db.commit()


def make_runtime(script, access_control=False):
    cfg = HarnessConfig.model_validate(
        {
            "switches": {"access_control": access_control},
            "models": {"default": "fake/model"},
            "approval": {"require_for": ["github.merge_*"]},
        }
    )
    reg = ToolRegistry()
    reg.add("github", merge_pull_request)
    reg.add("github", get_repo)
    gate = PolicyGate(cfg, SessionLocal)
    router = ScriptedRouter(script)
    graph = build_graph(
        router=router,
        registry=reg,
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(),
        checkpointer=InMemorySaver(),
    )
    return AgentRuntime(graph, gate, McpTools(reg, cfg, SessionLocal), max_steps=10), router


async def audit_rows(user_id):
    async with SessionLocal() as db:
        rows = await db.scalars(select(AuditLog).where(AuditLog.user_id == user_id))
        return [(r.tool, r.decision) for r in rows]


async def test_tool_call_runs_and_is_audited(user):
    who, sid = user
    rt, _ = make_runtime(
        [call("github__get_repo", repo="a/b"), AIMessage(content="It has 42 stars.")]
    )
    result = await rt.send(who, sid, "how popular is a/b?")
    assert result.reply == "It has 42 stars."
    assert result.pending_approval == []
    assert await audit_rows(who.user_id) == [("github.get_repo", "allowed")]


async def test_risky_tool_pauses_for_approval_then_runs(user):
    who, sid = user
    MERGED.clear()
    rt, _ = make_runtime(
        [call("github__merge_pull_request", repo="a/b", number=7), AIMessage(content="Merged.")]
    )
    paused = await rt.send(who, sid, "merge a/b#7")
    assert paused.pending_approval[0]["tool"] == "github.merge_pull_request"
    assert MERGED == []

    done = await rt.resume(who, sid, approved=True)
    assert done.reply == "Merged."
    assert MERGED == ["a/b#7"]
    assert await audit_rows(who.user_id) == [("github.merge_pull_request", "approved")]


async def test_rejected_approval_does_not_run(user):
    who, sid = user
    MERGED.clear()
    rt, _ = make_runtime(
        [call("github__merge_pull_request", repo="a/b", number=7), AIMessage(content="Okay.")]
    )
    await rt.send(who, sid, "merge a/b#7")
    await rt.resume(who, sid, approved=False)
    assert MERGED == []
    assert await audit_rows(who.user_id) == [("github.merge_pull_request", "rejected")]


async def test_access_control_hides_and_blocks_tools(user):
    who, sid = user
    # The model calls a tool it was never shown; the gate still blocks it at execution.
    rt, router = make_runtime(
        [call("github__get_repo", repo="a/b"), AIMessage(content="Not allowed.")],
        access_control=True,
    )
    result = await rt.send(who, sid, "describe a/b")
    assert router.seen_tools[0] == []
    assert result.reply == "Not allowed."
    assert await audit_rows(who.user_id) == [("github.get_repo", "denied")]
