"""Streamed runs that outlive their connection: reconnecting and cancelling."""

import asyncio
import uuid

import httpx
import pytest
from sqlalchemy import delete

from harness.agent import Event
from harness.agent import runs as runs_mod
from harness.agent.runs import RunManager
from harness.api.app import app
from harness.bootstrap import Harness
from harness.db import SessionLocal
from harness.storage import AgentSession, AuditLog, Usage
from tests.test_streaming import SLOW, RateLimited, Turn, make_runtime, parse_sse

# --- RunManager -------------------------------------------------------------------


def numbered(n, gate: asyncio.Event | None = None, wait_after: int = 0):
    """An event stream: run_started, then n text events, then done. Waits on `gate`
    after `wait_after` text events, if given."""

    async def gen():
        yield Event("run_started", {})
        for i in range(1, n + 1):
            if gate is not None and i == wait_after + 1:
                await gate.wait()
            yield Event("text_delta", {"text": str(i)})
        yield Event("done", {"status": "completed"})

    return gen()


async def take(subscription, count):
    out = []
    async for item in subscription:
        out.append(item)
        if len(out) == count:
            break
    return out


async def drain(subscription):
    return [item async for item in subscription if item is not None]


async def test_run_continues_without_subscribers_and_replays_from_a_point():
    gate = asyncio.Event()
    mgr = RunManager()
    sid = uuid.uuid4()
    run = await mgr.start(sid, numbered(3, gate, wait_after=1))

    sub = run.subscribe()
    first = await take(sub, 2)  # run_started, "1"; the run now waits on the gate
    await sub.aclose()  # the client went away
    assert [seq for seq, _ in first] == [1, 2]

    gate.set()
    await run.task
    assert run.done and run.last_seq == 5

    rest = await drain(mgr.get(sid).subscribe(after=2))
    assert [(seq, e.type, e.data.get("text")) for seq, e in rest] == [
        (3, "text_delta", "2"),
        (4, "text_delta", "3"),
        (5, "done", None),
    ]
    assert run.event_id(5) == f"{run.id}:5"


async def test_subscribers_see_the_same_live_events():
    gate = asyncio.Event()
    run = await RunManager().start(uuid.uuid4(), numbered(2, gate))
    a = asyncio.create_task(drain(run.subscribe()))
    b = asyncio.create_task(drain(run.subscribe()))
    await asyncio.sleep(0.01)
    gate.set()
    assert [s for s, _ in await a] == [s for s, _ in await b] == [1, 2, 3, 4]


async def test_heartbeat_while_nothing_happens():
    gate = asyncio.Event()
    run = await RunManager().start(uuid.uuid4(), numbered(1, gate))
    items = await take(run.subscribe(after=1, heartbeat=0.01), 2)
    assert items == [None, None]
    gate.set()
    await run.task


async def test_resync_when_missed_events_were_dropped(monkeypatch):
    monkeypatch.setattr(runs_mod, "MAX_EVENTS", 3)
    run = await RunManager().start(uuid.uuid4(), numbered(5))
    await run.task  # 7 events, only the last 3 kept
    items = await drain(run.subscribe(after=1))
    assert items[0][1].type == "resync"
    assert [seq for seq, _ in items[1:]] == [5, 6, 7]


async def test_cancel_ends_the_run_with_a_cancelled_error():
    gate = asyncio.Event()
    mgr = RunManager()
    sid = uuid.uuid4()
    run = await mgr.start(sid, numbered(1, gate))
    assert await mgr.cancel(sid) is True
    assert run.done
    seq, last = run.events[-1]
    assert last.type == "error" and last.data["code"] == "cancelled"
    assert await mgr.cancel(sid) is False  # nothing running now
    assert await mgr.cancel(uuid.uuid4()) is False


async def test_cancel_right_after_start_releases_the_session():
    """Cancelled before its task ever ran: the stream must still be closed, or the
    session's run lock (taken while pulling the first event) is never released."""
    closed = asyncio.Event()

    async def stream():
        try:
            yield Event("run_started", {})
            await asyncio.Event().wait()
        finally:
            closed.set()

    mgr = RunManager()
    sid = uuid.uuid4()
    run = await mgr.start(sid, stream())  # no await between start and cancel
    assert await mgr.cancel(sid) is True
    assert closed.is_set() and run.done
    assert run.events[-1][1].data["code"] == "cancelled"


async def test_finished_runs_are_forgotten_after_retention():
    mgr = RunManager(retention=0.0)
    sid = uuid.uuid4()
    run = await mgr.start(sid, numbered(0))
    await run.task
    await asyncio.sleep(0.001)
    assert mgr.get(sid) is None


async def test_refusals_raise_from_start():
    async def refused():
        raise RuntimeError("busy")
        yield  # pragma: no cover

    mgr = RunManager()
    sid = uuid.uuid4()
    with pytest.raises(RuntimeError, match="busy"):
        await mgr.start(sid, refused())
    assert mgr.get(sid) is None


# --- API --------------------------------------------------------------------------

SLOW_CALL = {"name": "github__slow_check", "args": {"repo": "a/b"}}


@pytest.fixture
async def client():
    created: list[str] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:

        def install(script):
            rt, reg, gate, mcp = make_runtime(script)
            app.state.harness = Harness(runtime=rt, registry=reg, gate=gate, mcp=mcp)
            return app.state.harness

        async def new_session() -> str:
            r = await c.post("/sessions", json={"title": "runs-test"})
            created.append(r.json()["id"])
            return created[-1]

        c.install, c.new_session = install, new_session  # type: ignore[attr-defined]
        yield c
    await app.state.harness.runs.close()
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(Usage).where(Usage.session_id.in_(created)))
        await db.execute(delete(AuditLog).where(AuditLog.session_id.in_(created)))
        await db.execute(delete(AgentSession).where(AgentSession.id.in_(created)))
        await db.commit()


async def wait_until(condition):
    """Poll until condition() holds (at most 2 s). Polling is fine in a test."""
    async with asyncio.timeout(2.0):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


async def test_reconnect_gets_missed_and_live_events(client):
    SLOW.clear()
    h = client.install([Turn(text="Checking.", calls=[SLOW_CALL]), Turn(text="All good.")])
    sid = await client.new_session()

    original = asyncio.create_task(
        client.post(f"/sessions/{sid}/messages/stream", json={"text": "check a/b"})
    )
    await wait_until(lambda: (r := h.runs.get(uuid.UUID(sid))) and r.last_seq >= 3)
    run = h.runs.get(uuid.UUID(sid))

    # A dropped client reconnects with the last id it saw.
    reconnect = asyncio.create_task(
        client.get(f"/sessions/{sid}/events", headers={"Last-Event-ID": f"{run.id}:2"})
    )
    await asyncio.sleep(0.02)
    SLOW.set()
    full, resumed = await original, await reconnect

    full_events = parse_sse(full.text)
    resumed_events = parse_sse(resumed.text)
    assert resumed_events == full_events[2:]  # everything after event 2, nothing twice
    assert resumed_events[-1][0] == "done"
    assert f"id: {run.id}:1\n" in full.text

    # After it finished: ?after= still works, and an old run's id replays from the start.
    r = await client.get(f"/sessions/{sid}/events", params={"after": len(full_events) - 1})
    assert parse_sse(r.text) == full_events[-1:]
    r = await client.get(f"/sessions/{sid}/events", headers={"Last-Event-ID": "oldrun:9"})
    assert parse_sse(r.text) == full_events


async def test_no_run_to_reconnect_to(client):
    client.install([])
    sid = await client.new_session()
    assert (await client.get(f"/sessions/{sid}/events")).status_code == 204


async def test_busy_session_points_to_reconnect_and_cancel(client):
    SLOW.clear()
    h = client.install([Turn(calls=[SLOW_CALL]), Turn(text="Done.")])
    sid = await client.new_session()
    first = asyncio.create_task(
        client.post(f"/sessions/{sid}/messages/stream", json={"text": "go"})
    )
    await wait_until(lambda: (r := h.runs.get(uuid.UUID(sid))) and r.last_seq >= 2)

    busy = await client.post(f"/sessions/{sid}/messages/stream", json={"text": "again"})
    assert busy.status_code == 409
    assert "/events" in busy.json()["detail"] and "/cancel" in busy.json()["detail"]
    SLOW.set()
    await first


async def test_cancel_stops_the_run_and_the_session_stays_usable(client):
    SLOW.clear()
    h = client.install([Turn(calls=[SLOW_CALL]), Turn(text="Fresh start.")])
    sid = await client.new_session()
    stream = asyncio.create_task(
        client.post(f"/sessions/{sid}/messages/stream", json={"text": "slow"})
    )
    await wait_until(lambda: (r := h.runs.get(uuid.UUID(sid))) and r.last_seq >= 2)

    assert (await client.post(f"/sessions/{sid}/cancel")).status_code == 204
    events = parse_sse((await stream).text)
    assert events[-1] == (
        "error",
        {"code": "cancelled", "message": "the run was cancelled", "retryable": False},
    )
    assert (await client.post(f"/sessions/{sid}/cancel")).status_code == 409

    r = await client.post(f"/sessions/{sid}/messages/stream", json={"text": "try again"})
    assert parse_sse(r.text)[-1][1]["reply"] == "Fresh start. "


# --- the non-streaming endpoints run the same way ---------------------------------


async def test_blocking_run_failures_carry_a_code(client):
    client.install([Turn(error=RateLimited("slow down"))])
    sid = await client.new_session()
    r = await client.post(f"/sessions/{sid}/messages", json={"text": "hi"})
    assert r.status_code == 429
    body = r.json()
    assert body["code"] == "rate_limited" and body["retryable"] is True
    assert "slow down" in body["detail"]


async def test_blocking_step_limit_is_a_422_with_a_code(client):
    look = {"name": "github__get_repo", "args": {"repo": "a/b"}}
    rt, reg, gate, mcp = make_runtime([Turn(calls=[look]), Turn(calls=[look])], max_steps=1)
    app.state.harness = Harness(runtime=rt, registry=reg, gate=gate, mcp=mcp)
    sid = await client.new_session()
    r = await client.post(f"/sessions/{sid}/messages", json={"text": "loop"})
    assert r.status_code == 422 and r.json()["code"] == "step_limit"


async def test_blocking_run_answers_with_reply_and_pending_approval(client):
    merge = {"name": "github__merge_pull_request", "args": {"repo": "a/b", "number": 7}}
    client.install([Turn(text="Merging.", calls=[merge]), Turn(text="Done.")])
    sid = await client.new_session()
    r = await client.post(f"/sessions/{sid}/messages", json={"text": "merge"})
    assert r.status_code == 200
    assert r.json()["pending_approval"][0]["tool"] == "github.merge_pull_request"
    r = await client.post(f"/sessions/{sid}/approval", json={"approved": True})
    assert r.json() == {"reply": "Done. ", "pending_approval": [], "model": None}


async def test_blocking_run_can_be_cancelled_and_reconnected_to(client):
    SLOW.clear()
    h = client.install([Turn(text="Checking.", calls=[SLOW_CALL]), Turn(text="Fine.")])
    sid = await client.new_session()
    blocking = asyncio.create_task(
        client.post(f"/sessions/{sid}/messages", json={"text": "check a/b"})
    )
    await wait_until(lambda: (r := h.runs.get(uuid.UUID(sid))) and r.last_seq >= 3)

    follower = asyncio.create_task(client.get(f"/sessions/{sid}/events"))
    await asyncio.sleep(0.02)
    assert (await client.post(f"/sessions/{sid}/cancel")).status_code == 204

    r = await blocking
    assert r.status_code == 409 and r.json()["code"] == "cancelled"
    events = parse_sse((await follower).text)
    assert events[0][0] == "run_started" and events[-1][1]["code"] == "cancelled"
    SLOW.set()
