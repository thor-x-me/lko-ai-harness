"""Streamed runs (AgentRuntime.stream, SSE endpoints) and session history, which uses
the same event shapes."""

import asyncio
import json
import uuid
from dataclasses import dataclass, field

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import agenerate_from_stream
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete

from harness.agent import AgentRuntime, ApprovalPending, UnknownCursor, build_graph
from harness.api import app as app_module
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import AgentConfig, HarnessConfig
from harness.db import SessionLocal
from harness.identity import ensure_admin
from harness.policy import PolicyGate
from harness.storage import AgentSession, AuditLog, Usage, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools
from tests.test_agent import MERGED, get_repo, merge_pull_request


@dataclass
class Turn:
    """One scripted model reply, streamed word by word."""

    text: str = ""
    thinking: str = ""
    calls: list[dict] = field(default_factory=list)  # {"name", "args"}
    error: Exception | None = None


class StreamingFake(BaseChatModel):
    """A chat model that really streams: reasoning, text chunks, then tool calls."""

    script: list[Turn]

    @property
    def _llm_type(self) -> str:
        return "streaming-fake"

    def _generate(self, *args, **kwargs):
        raise NotImplementedError

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        turn = self.script.pop(0)
        if turn.error:
            raise turn.error
        if turn.thinking:
            block = {"type": "reasoning", "reasoning": turn.thinking, "index": 0}
            yield ChatGenerationChunk(message=AIMessageChunk(content=[block]))
        for word in turn.text.split(" ") if turn.text else []:
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
        chunks = [
            {"name": c["name"], "args": json.dumps(c["args"]), "id": uuid.uuid4().hex, "index": i}
            for i, c in enumerate(turn.calls)
        ]
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", tool_call_chunks=chunks, usage_metadata=usage)
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await agenerate_from_stream(self._astream(messages, stop, run_manager, **kwargs))


SLOW = asyncio.Event()  # slow_check waits on this


@tool
async def slow_check(repo: str) -> str:
    """Run a slow check."""
    await SLOW.wait()
    return "ok"


class StreamingRouter:
    primary_id = "fake/model"

    def __init__(self, script: list[Turn]):
        self.model = StreamingFake(script=list(script))

    def with_tools(self, _tools, model_id=None, **_):
        return self.model

    def cost(self, *_):
        return 0.0


def make_runtime(script: list[Turn], max_steps: int = 10, checkpointer=None):
    cfg = HarnessConfig.model_validate(
        {"models": {"default": "fake/model"}, "approval": {"require_for": ["github.merge_*"]}}
    )
    reg = ToolRegistry()
    reg.add("github", merge_pull_request)
    reg.add("github", get_repo)
    reg.add("github", slow_check)
    gate = PolicyGate(cfg, SessionLocal)
    graph = build_graph(
        router=StreamingRouter(script),
        registry=reg,
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(),
        checkpointer=checkpointer or InMemorySaver(),
    )
    mcp = McpTools(reg, cfg, SessionLocal)
    return AgentRuntime(graph, gate, mcp, max_steps=max_steps), reg, gate, mcp


async def collect(events):
    return [e async for e in events]


def of(events, kind):
    return [e.data for e in events if e.type == kind]


async def test_stream_reports_thinking_text_tool_calls_and_results(user):
    who, sid = user
    rt, *_ = make_runtime(
        [
            Turn(
                thinking="I should look it up.",
                text="Checking.",
                calls=[{"name": "github__get_repo", "args": {"repo": "a/b"}}],
            ),
            Turn(text="It has 42 stars."),
        ]
    )
    events = await collect(rt.stream(who, sid, "how popular is a/b?"))
    types = [e.type for e in events]

    assert types[0] == "run_started" and types[-1] == "done"
    assert of(events, "thinking_delta") == [{"text": "I should look it up."}]
    assert "".join(d["text"] for d in of(events, "text_delta")) == "Checking. It has 42 stars. "
    [tool_call] = of(events, "tool_call")
    assert tool_call["tool"] == "github.get_repo" and tool_call["args"] == {"repo": "a/b"}
    [result] = of(events, "tool_result")
    assert result == {
        "tool_call_id": tool_call["tool_call_id"],
        "tool": "github.get_repo",
        "status": "success",
        "content": "a/b: 42 stars",
    }
    # Order: the call is announced before its result, and both before the final text.
    assert types.index("tool_call") < types.index("tool_result") < types.index("done")
    [done] = of(events, "done")
    assert done["status"] == "completed"
    assert done["reply"] == "It has 42 stars. "
    assert done["usage"] == {"input_tokens": 20, "output_tokens": 10}


async def test_stream_pauses_for_approval_and_resumes(user):
    who, sid = user
    MERGED.clear()
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    rt, *_ = make_runtime([Turn(calls=[merge]), Turn(text="Merged.")])

    paused = await collect(rt.stream(who, sid, "merge a/b#7"))
    [ask] = of(paused, "approval_required")
    assert ask["tool"] == "github.merge_pull_request"
    assert of(paused, "done") == [
        {
            "status": "paused",
            "reply": "",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "model": None,  # no ModelChoices wired in: the router's default
        }
    ]
    assert MERGED == []

    with pytest.raises(ApprovalPending):
        await collect(rt.stream(who, sid, "something else"))

    resumed = await collect(rt.stream_resume(who, sid, approved=True))
    assert [r["status"] for r in of(resumed, "tool_result")] == ["success"]
    assert of(resumed, "done")[0]["status"] == "completed"
    assert MERGED == ["a/b#7"]


async def test_rejected_tool_is_an_error_result_not_a_run_error(user):
    who, sid = user
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    rt, *_ = make_runtime([Turn(calls=[merge]), Turn(text="Okay, not merging.")])
    await collect(rt.stream(who, sid, "merge a/b#7"))
    events = await collect(rt.stream_resume(who, sid, approved=False))
    [result] = of(events, "tool_result")
    assert result["status"] == "error" and "rejected" in result["content"]
    assert of(events, "error") == []
    assert of(events, "done")[0]["reply"] == "Okay, not merging. "


class RateLimited(Exception):
    status_code = 429


async def test_provider_error_becomes_a_clear_error_event(user):
    who, sid = user
    rt, *_ = make_runtime([Turn(error=RateLimited("slow down"))])
    events = await collect(rt.stream(who, sid, "hi"))
    assert [e.type for e in events] == ["run_started", "error"]
    [err] = of(events, "error")
    assert err["code"] == "rate_limited" and err["retryable"] is True
    assert "slow down" in err["message"]


async def test_step_limit_is_an_error_event(user):
    who, sid = user
    look = {"name": "github__get_repo", "args": {"repo": "a/b"}}
    rt, *_ = make_runtime([Turn(calls=[look]), Turn(calls=[look])], max_steps=1)
    events = await collect(rt.stream(who, sid, "loop"))
    assert events[-1].type == "error"
    assert events[-1].data["code"] == "step_limit"


async def test_unknown_failure_does_not_leak_details(user):
    who, sid = user
    rt, *_ = make_runtime([Turn(error=RuntimeError("password=hunter2"))])
    events = await collect(rt.stream(who, sid, "hi"))
    [err] = of(events, "error")
    assert err["code"] == "internal" and "hunter2" not in err["message"]


async def test_closing_the_stream_cancels_the_run_and_frees_the_session(user):
    who, sid = user
    SLOW.clear()
    slow = {"name": "github__slow_check", "args": {"repo": "a/b"}}
    rt, *_ = make_runtime([Turn(calls=[slow]), Turn(text="Fine.")])

    events = rt.stream(who, sid, "check a/b")
    async for e in events:
        if e.type == "tool_call":
            break
    task = asyncio.create_task(anext(events))  # now blocked inside slow_check
    await asyncio.sleep(0.05)
    task.cancel()  # what a client disconnect does to the SSE producer
    with pytest.raises(asyncio.CancelledError):
        await task
    await events.aclose()

    # The lock is released, and the unanswered tool call doesn't break the session.
    after = await collect(rt.stream(who, sid, "never mind"))
    assert of(after, "done")[0]["reply"] == "Fine. "


async def test_history_replays_the_conversation_in_stream_shapes(user):
    who, sid = user
    look = {"name": "github__get_repo", "args": {"repo": "a/b"}}
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    rt, *_ = make_runtime(
        [
            Turn(thinking="Look it up.", text="Checking.", calls=[look]),
            Turn(text="42 stars."),
            Turn(calls=[merge]),
        ]
    )
    streamed = await collect(rt.stream(who, sid, "how popular is a/b?"))
    await collect(rt.stream(who, sid, "merge a/b#7"))

    page = await rt.history(sid)
    status, items = page.status, page.items
    assert status == "paused" and page.before is None
    assert page.pending[0]["tool"] == "github.merge_pull_request"
    assert [(e.type, e.data.get("text") or e.data.get("tool")) for e in items] == [
        ("user_message", "how popular is a/b?"),
        ("thinking", "Look it up."),
        ("text", "Checking. "),
        ("tool_call", "github.get_repo"),
        ("tool_result", "github.get_repo"),
        ("text", "42 stars. "),
        ("user_message", "merge a/b#7"),
        ("tool_call", "github.merge_pull_request"),
        ("approval_required", "github.merge_pull_request"),
    ]
    # Tool events are identical to the streamed ones, so clients render both the same way.
    assert of(items, "tool_call")[0] == of(streamed, "tool_call")[0]
    assert of(items, "tool_result") == of(streamed, "tool_result")

    await collect(rt.stream_resume(who, sid, approved=False))
    page = await rt.history(sid)
    status, items = page.status, page.items
    assert status == "idle"
    assert items[-1].type == "tool_result" and items[-1].data["status"] == "error"


async def test_history_of_a_running_session_shows_saved_steps(user):
    who, sid = user
    SLOW.clear()
    slow = {"name": "github__slow_check", "args": {"repo": "a/b"}}
    rt, *_ = make_runtime([Turn(calls=[slow]), Turn(text="Fine.")])

    run = asyncio.create_task(collect(rt.stream(who, sid, "check a/b")))
    await asyncio.sleep(0.05)  # the run is now inside slow_check
    page = await rt.history(sid)
    status, items = page.status, page.items
    assert status == "running"
    assert [e.type for e in items] == ["user_message", "tool_call"]

    SLOW.set()
    await run
    assert (await rt.history(sid)).status == "idle"


async def test_history_of_a_new_session_is_empty(user):
    who, sid = user
    rt, *_ = make_runtime([])
    page = await rt.history(sid)
    assert (page.status, page.items, page.pending, page.before) == ("idle", [], [], None)


async def test_history_pages_by_turn_from_the_newest(user):
    who, sid = user
    look = {"name": "github__get_repo", "args": {"repo": "a/b"}}
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    rt, *_ = make_runtime(
        [
            Turn(text="One."),
            Turn(calls=[look]),
            Turn(text="Two."),
            Turn(text="Three."),
            Turn(calls=[merge]),
        ]
    )
    for text in ("first", "second", "third", "fourth"):
        await collect(rt.stream(who, sid, text))

    def said(page):
        return [e.data.get("text") or e.type for e in page.items]

    newest = await rt.history(sid, turns=2)
    assert said(newest) == ["third", "Three. ", "fourth", "tool_call", "approval_required"]
    assert newest.pending and newest.before

    older = await rt.history(sid, turns=2, before=newest.before)
    # The second turn's tool call and its result stay together on one page.
    assert said(older) == ["first", "One. ", "second", "tool_call", "tool_result", "Two. "]
    assert older.before is None
    assert older.pending == newest.pending  # still paused, but no approval item here

    assert said(await rt.history(sid, turns=1, before=newest.before)) == [
        "second",
        "tool_call",
        "tool_result",
        "Two. ",
    ]
    everything = await rt.history(sid)
    assert len(everything.items) == len(older.items) + len(newest.items)

    with pytest.raises(UnknownCursor):
        await rt.history(sid, before="not-a-message")
    ai_id = next(  # a cursor must be the start of a turn, not any message
        m.id
        for m in (await rt.graph.aget_state(rt._config(sid))).values["messages"]
        if m.type == "ai"
    )
    with pytest.raises(UnknownCursor):
        await rt.history(sid, before=ai_id)


# --- SSE endpoints ---------------------------------------------------------------


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture
async def client():
    created: list[str] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:

        def install(script):
            rt, reg, gate, mcp = make_runtime(script)
            app.state.harness = Harness(runtime=rt, registry=reg, gate=gate, mcp=mcp)

        async def new_session() -> str:
            r = await c.post("/sessions", json={"title": "streaming-test"})
            r.raise_for_status()
            created.append(r.json()["id"])
            return created[-1]

        c.install, c.new_session = install, new_session  # type: ignore[attr-defined]
        yield c
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(Usage).where(Usage.session_id.in_(created)))
        await db.execute(delete(AuditLog).where(AuditLog.session_id.in_(created)))
        await db.execute(delete(AgentSession).where(AgentSession.id.in_(created)))
        await db.commit()


async def test_sse_endpoint_streams_events(client):
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    client.install([Turn(text="Merging now.", calls=[merge]), Turn(text="Merged.")])
    sid = await client.new_session()
    MERGED.clear()

    r = await client.post(f"/sessions/{sid}/messages/stream", json={"text": "merge a/b#7"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [t for t, _ in events] == [
        "run_started",
        "text_delta",
        "text_delta",
        "tool_call",
        "approval_required",
        "done",
    ]

    # Refusals come back as HTTP errors before any stream starts.
    busy = await client.post(f"/sessions/{sid}/messages/stream", json={"text": "hi"})
    assert busy.status_code == 409
    assert busy.json()["pending_approval"][0]["tool"] == "github.merge_pull_request"

    r = await client.post(f"/sessions/{sid}/approval/stream", json={"approved": True})
    events = parse_sse(r.text)
    assert events[-1] == (
        "done",
        {
            "status": "completed",
            "reply": "Merged. ",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "model": None,
        },
    )
    assert MERGED == ["a/b#7"]

    nothing = await client.post(f"/sessions/{sid}/approval/stream", json={"approved": True})
    assert nothing.status_code == 409


async def test_sse_sends_heartbeats_while_a_tool_runs(client, monkeypatch):
    monkeypatch.setattr(app_module, "HEARTBEAT_SECONDS", 0.02)
    SLOW.clear()
    slow = {"name": "github__slow_check", "args": {"repo": "a/b"}}
    client.install([Turn(calls=[slow]), Turn(text="Done.")])
    sid = await client.new_session()

    asyncio.get_running_loop().call_later(0.2, SLOW.set)
    r = await client.post(f"/sessions/{sid}/messages/stream", json={"text": "check"})
    assert ": ping" in r.text
    assert parse_sse(r.text)[-1][1]["status"] == "completed"


async def test_history_endpoint(client):
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    client.install([Turn(text="Merging.", calls=[merge])])
    sid = await client.new_session()
    await client.post(f"/sessions/{sid}/messages/stream", json={"text": "merge a/b#7"})

    r = await client.get(f"/sessions/{sid}/messages")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid and body["title"] == "streaming-test"
    assert body["status"] == "paused"
    assert body["pending_approval"][0]["tool"] == "github.merge_pull_request"
    assert [i["type"] for i in body["items"]] == [
        "user_message",
        "text",
        "tool_call",
        "approval_required",
    ]
    assert body["items"][0]["data"] == {"text": "merge a/b#7"}
    assert body["before"] is None


async def test_history_endpoint_pages(client):
    client.install([Turn(text="A."), Turn(text="B."), Turn(text="C.")])
    sid = await client.new_session()
    for text in ("one", "two", "three"):
        await client.post(f"/sessions/{sid}/messages/stream", json={"text": text})

    body = (await client.get(f"/sessions/{sid}/messages", params={"turns": 2})).json()
    assert [i["data"]["text"] for i in body["items"]] == ["two", "B. ", "three", "C. "]
    r = await client.get(f"/sessions/{sid}/messages", params={"before": body["before"]})
    assert [i["data"]["text"] for i in r.json()["items"]] == ["one", "A. "]
    assert r.json()["before"] is None

    assert (
        await client.get(f"/sessions/{sid}/messages", params={"before": "x"})
    ).status_code == 400
    assert (await client.get(f"/sessions/{sid}/messages", params={"turns": 0})).status_code == 422


async def test_history_endpoint_hides_other_users_sessions(client):
    client.install([])
    async with SessionLocal() as db:
        await ensure_admin(db)
        other = User(username=f"other-{uuid.uuid4().hex[:8]}")
        db.add(other)
        await db.commit()
        theirs = AgentSession(user_id=other.id)
        db.add(theirs)
        await db.commit()
    try:
        r = await client.get(f"/sessions/{theirs.id}/messages")
        assert r.status_code == 404
    finally:
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.id == other.id))
            await db.commit()
