"""State shared across workers: run leases and OAuth refresh claims.

Each "worker" here is its own RunLeases / AgentRuntime / McpOAuth with its own
in-process locks; only the database is shared, as between real workers."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, select, update

from harness.agent import SessionBusy
from harness.agent.leases import RunLeases
from harness.agent.runs import RunManager
from harness.db import SessionLocal
from harness.storage import McpOAuthToken, SessionRun
from tests.test_oauth import MCP_URL, FakeProvider, _expire_soon, connect, make_oauth, owner  # noqa: F401
from tests.test_streaming import SLOW, Turn, collect, make_runtime, of


@pytest.fixture
async def sid():
    session_id = uuid.uuid4()
    yield session_id
    async with SessionLocal() as db:
        await db.execute(delete(SessionRun).where(SessionRun.session_id == session_id))
        await db.commit()


def worker(name: str, **kw) -> RunLeases:
    return RunLeases(SessionLocal, worker_id=name, **kw)


async def wait_until(check):
    """Poll an async check until it is true (2 s at most): the state is in Postgres."""
    async with asyncio.timeout(2.0):
        while not await check():  # noqa: ASYNC110
            await asyncio.sleep(0.02)


async def test_one_lease_per_session_across_workers(sid):
    a, b = worker("a"), worker("b")
    lease = await a.acquire(sid)
    assert lease is not None
    assert await b.acquire(sid) is None
    assert await b.held(sid)
    await lease.release()
    assert not await b.held(sid)
    again = await b.acquire(sid)
    assert again is not None
    await again.release()


async def test_a_dead_workers_lease_expires(sid):
    dead = worker("dead", ttl_seconds=0.1, renew_seconds=3600)  # never renews
    await dead.acquire(sid)
    assert await worker("b").acquire(sid) is None
    await asyncio.sleep(0.15)
    lease = await worker("b").acquire(sid)
    assert lease is not None
    await lease.release()


async def test_renewal_keeps_a_lease_past_its_ttl(sid):
    a = worker("a", ttl_seconds=0.2, renew_seconds=0.05)
    lease = await a.acquire(sid)
    await asyncio.sleep(0.4)
    assert await worker("b").acquire(sid) is None
    await lease.release()


async def test_cancel_from_another_worker_reaches_the_holder_once(sid):
    asked = []
    a = worker("a", renew_seconds=0.05)

    async def on_cancel(session_id):
        asked.append(session_id)

    a.on_cancel = on_cancel
    lease = await a.acquire(sid)
    assert await worker("b").request_cancel(sid)
    await asyncio.sleep(0.25)  # several renewals
    assert asked == [sid]
    await lease.release()
    assert not await worker("b").request_cancel(sid)  # nothing running now


async def test_a_lost_lease_stops_the_run(sid):
    asked = []
    a = worker("a", renew_seconds=0.05)

    async def on_cancel(session_id):
        asked.append(session_id)

    a.on_cancel = on_cancel
    lease = await a.acquire(sid)
    async with SessionLocal() as db:  # another worker took it over after a stall
        await db.execute(
            update(SessionRun).where(SessionRun.session_id == sid).values(holder="b:x")
        )
        await db.commit()
    await asyncio.sleep(0.15)
    assert asked == [sid]
    await lease.release()  # doesn't delete b's lease
    async with SessionLocal() as db:
        assert await db.scalar(select(SessionRun.holder).where(SessionRun.session_id == sid))


async def test_runtimes_on_two_workers_never_run_one_session_at_once(user):
    who, sid = user
    SLOW.clear()
    slow = {"name": "github__slow_check", "args": {"repo": "a/b"}}
    rt_a, *_ = make_runtime([Turn(calls=[slow]), Turn(text="Fine.")])
    rt_b, *_ = make_runtime([Turn(text="Too soon.")])
    rt_a.leases, rt_b.leases = worker("a"), worker("b")

    run = asyncio.create_task(collect(rt_a.stream(who, sid, "check a/b")))
    await wait_until(lambda: rt_b.is_running(sid))
    with pytest.raises(SessionBusy):
        await anext(rt_b.stream(who, sid, "hello"))
    assert (await rt_b.history(sid)).status == "running"

    SLOW.set()
    assert of(await run, "done")[0]["status"] == "completed"
    assert not await rt_b.is_running(sid)  # released when the run ended


async def test_cancel_on_another_worker_stops_a_streamed_run(user):
    who, sid = user
    SLOW.clear()
    slow = {"name": "github__slow_check", "args": {"repo": "a/b"}}
    rt_a, *_ = make_runtime([Turn(calls=[slow]), Turn(text="Fine.")])
    rt_a.leases = worker("a", renew_seconds=0.05)
    runs_a = RunManager()
    rt_a.leases.on_cancel = runs_a.cancel

    run = await runs_a.start(sid, rt_a.stream(who, sid, "check a/b"))
    await wait_until(lambda: worker("b").held(sid))
    assert await worker("b").request_cancel(sid)  # POST /cancel landed on worker b

    async def finished():
        return run.done

    await wait_until(finished)
    events = [e for _, e in run.events]
    assert events[-1].type == "error" and events[-1].data["code"] == "cancelled"
    assert not await worker("b").held(sid)
    SLOW.set()


async def test_workers_refresh_an_oauth_token_once(owner):  # noqa: F811
    provider = FakeProvider()
    await connect(make_oauth(provider), provider, owner.id)
    await _expire_soon(owner.id)
    before = len(provider.token_requests)

    # Two workers: separate McpOAuth objects, so separate in-process locks.
    tokens = await asyncio.gather(
        *(make_oauth(provider).access_token(owner.id, "gh", MCP_URL) for _ in range(4))
    )
    assert tokens == ["at-2"] * 4
    assert len(provider.token_requests) == before + 1  # the refresh token was spent once
    async with SessionLocal() as db:
        row = await db.scalar(select(McpOAuthToken).where(McpOAuthToken.user_id == owner.id))
    assert row.refreshing_until is None


async def test_a_crashed_workers_refresh_claim_lapses(owner):  # noqa: F811
    provider = FakeProvider()
    oauth = make_oauth(provider)
    await connect(oauth, provider, owner.id)
    await _expire_soon(owner.id)
    async with SessionLocal() as db:
        await db.execute(
            update(McpOAuthToken)
            .where(McpOAuthToken.user_id == owner.id)
            .values(refreshing_until=datetime.now(UTC) - timedelta(seconds=1))
        )
        await db.commit()
    assert await oauth.access_token(owner.id, "gh", MCP_URL) == "at-2"
