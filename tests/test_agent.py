"""End-to-end agent loop against the dev Postgres (docker compose up), with a scripted model."""

import uuid

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from harness.agent import (
    AgentRuntime,
    ApprovalPending,
    NothingPending,
    StepLimitReached,
    build_graph,
)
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
        self.inputs: list[list] = []  # the messages each model call received

    def with_tools(self, tools):
        self.seen_tools.append([t.name for t in tools])

        def reply(msgs):
            self.inputs.append(list(msgs))
            return self.script.pop(0)

        return RunnableLambda(reply)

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


def make_runtime(script, access_control=False, max_steps=10):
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
    return AgentRuntime(graph, gate, McpTools(reg, cfg, SessionLocal), max_steps=max_steps), router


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


# --- Regression tests: parallel approvals, stuck sessions, stale replies -------------


async def test_parallel_calls_with_approval_run_each_tool_once(user):
    who, sid = user
    MERGED.clear()
    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "github__get_repo", "args": {"repo": "a/b"}, "id": "c1"},
            {
                "name": "github__merge_pull_request",
                "args": {"repo": "a/b", "number": 7},
                "id": "c2",
            },
        ],
    )
    rt, _ = make_runtime([both, AIMessage(content="Done.")])
    paused = await rt.send(who, sid, "describe and merge a/b#7")
    assert [p["tool"] for p in paused.pending_approval] == ["github.merge_pull_request"]

    done = await rt.resume(who, sid, approved=True)
    assert done.reply == "Done."
    assert MERGED == ["a/b#7"]
    assert sorted(await audit_rows(who.user_id)) == [
        ("github.get_repo", "allowed"),
        ("github.merge_pull_request", "approved"),
    ]


async def test_two_approvals_in_one_turn_are_asked_one_at_a_time(user):
    who, sid = user
    MERGED.clear()
    two = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "github__merge_pull_request",
                "args": {"repo": "a/b", "number": 1},
                "id": "m1",
            },
            {
                "name": "github__merge_pull_request",
                "args": {"repo": "a/b", "number": 2},
                "id": "m2",
            },
        ],
    )
    rt, _ = make_runtime([two, AIMessage(content="One merged.")])
    first = await rt.send(who, sid, "merge both")
    assert [p["tool_call_id"] for p in first.pending_approval] == ["m1"]

    second = await rt.resume(who, sid, approved=False)
    assert [p["tool_call_id"] for p in second.pending_approval] == ["m2"]
    assert MERGED == []

    done = await rt.resume(who, sid, approved=True)
    assert done.reply == "One merged."
    assert MERGED == ["a/b#2"]
    assert sorted(await audit_rows(who.user_id)) == [
        ("github.merge_pull_request", "approved"),
        ("github.merge_pull_request", "rejected"),
    ]


async def test_new_message_while_paused_is_refused_and_session_survives(user):
    who, sid = user
    MERGED.clear()
    rt, _ = make_runtime(
        [call("github__merge_pull_request", repo="a/b", number=7), AIMessage(content="Merged.")]
    )
    await rt.send(who, sid, "merge a/b#7")
    with pytest.raises(ApprovalPending) as exc:
        await rt.send(who, sid, "actually, never mind")
    assert exc.value.pending[0]["tool"] == "github.merge_pull_request"

    done = await rt.resume(who, sid, approved=True)
    assert done.reply == "Merged."
    assert MERGED == ["a/b#7"]


async def test_resume_with_nothing_pending_is_refused(user):
    who, sid = user
    rt, _ = make_runtime([AIMessage(content="Hi.")])
    with pytest.raises(NothingPending):
        await rt.resume(who, sid, approved=True)
    await rt.send(who, sid, "hello")
    with pytest.raises(NothingPending):
        await rt.resume(who, sid, approved=True)


async def test_step_limit_is_a_clear_error_and_session_stays_usable(user):
    who, sid = user
    rt, _ = make_runtime(
        [
            call("github__get_repo", repo="a/b"),
            call("github__get_repo", repo="c/d"),
            AIMessage(content="Back on track."),
        ],
        max_steps=2,
    )
    with pytest.raises(StepLimitReached):
        await rt.send(who, sid, "keep going")
    assert (await rt.send(who, sid, "try again")).reply == "Back on track."


async def test_unanswered_tool_calls_are_closed_before_the_next_model_call(user):
    who, sid = user
    rt, router = make_runtime([AIMessage(content="Back on track.")])
    # What a crash between the model's reply and the tools step leaves behind.
    await rt.graph.aupdate_state(
        rt._config(sid),
        {"messages": [call("github__get_repo", repo="a/b")]},
        as_node="agent",
    )
    done = await rt.send(who, sid, "try again")
    assert done.reply == "Back on track."
    history = router.inputs[-1]
    answered = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
    asked = {c["id"] for m in history if isinstance(m, AIMessage) for c in m.tool_calls}
    assert asked and asked <= answered


async def test_paused_turn_does_not_repeat_previous_reply(user):
    who, sid = user
    rt, _ = make_runtime(
        [
            AIMessage(content="First answer."),
            call("github__merge_pull_request", repo="a/b", number=7),
        ]
    )
    assert (await rt.send(who, sid, "hi")).reply == "First answer."
    paused = await rt.send(who, sid, "merge a/b#7")
    assert paused.pending_approval
    assert paused.reply == ""
