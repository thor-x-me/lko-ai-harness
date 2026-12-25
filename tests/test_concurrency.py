"""Concurrency through the real API, DB pool and Postgres checkpointer, with a scripted model."""

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from sqlalchemy import delete

from harness.agent import AgentRuntime, build_graph
from harness.api.app import app
from harness.bootstrap import Harness, open_checkpointer
from harness.config import AgentConfig, HarnessConfig
from harness.db import SessionLocal, engine
from harness.policy import PolicyGate
from harness.storage import AgentSession, Usage
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools

# More than the old default pool (5 + 10), so holding a connection per run would fail.
RUNS = 30


class GatedRouter:
    """Stands in for ModelRouter: every model call waits on `gate` before replying."""

    primary_id = "fake/model"

    def __init__(self, gate):
        self.gate = gate

    def with_tools(self, _tools, model_id=None, **_):
        async def reply(_msgs):
            await self.gate()
            return AIMessage(content="done")

        return RunnableLambda(reply)

    def cost(self, *_):
        return 0.0


@pytest.fixture
async def api():
    """Yields (client, install) where install(gate) wires a harness whose model waits on gate."""
    async with open_checkpointer() as checkpointer:
        cfg = HarnessConfig.model_validate({"models": {"default": "fake/model"}})
        gate_policy = PolicyGate(cfg, SessionLocal)
        registry = ToolRegistry()
        mcp = McpTools(registry, cfg, SessionLocal)

        def install(gate):
            graph = build_graph(
                router=GatedRouter(gate),
                registry=registry,
                gate=gate_policy,
                sessionmaker=SessionLocal,
                agent_cfg=AgentConfig(),
                checkpointer=checkpointer,
            )
            app.state.harness = Harness(
                runtime=AgentRuntime(graph, gate_policy, mcp, max_steps=5),
                registry=registry,
                gate=gate_policy,
                mcp=mcp,
            )

        created: list[str] = []
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def new_session() -> str:
                r = await client.post("/sessions", json={"title": "concurrency-test"})
                r.raise_for_status()
                created.append(r.json()["id"])
                return created[-1]

            client.new_session = new_session  # type: ignore[attr-defined]
            yield client, install

        del app.state.harness
        async with SessionLocal() as db:
            await db.execute(delete(Usage).where(Usage.session_id.in_(created)))
            await db.execute(delete(AgentSession).where(AgentSession.id.in_(created)))
            await db.commit()
        for sid in created:
            await checkpointer.adelete_thread(sid)


async def test_many_concurrent_runs_complete(api):
    client, install = api
    barrier = asyncio.Barrier(RUNS)
    install(barrier.wait)  # nobody gets a reply until all RUNS are inside a model call
    sessions = [await client.new_session() for _ in range(RUNS)]

    async def send(sid):
        return await client.post(f"/sessions/{sid}/messages", json={"text": "hi"})

    responses = await asyncio.wait_for(asyncio.gather(*(send(s) for s in sessions)), timeout=20)

    assert [r.status_code for r in responses] == [200] * RUNS
    assert all(r.json()["reply"] == "done" for r in responses)
    # Runs no longer pin connections: the pool never had to grow past its idle size.
    assert engine.pool.checkedout() == 0


async def test_second_run_on_busy_session_gets_409(api):
    client, install = api
    started, release = asyncio.Event(), asyncio.Event()

    async def hold():
        started.set()
        await release.wait()

    install(hold)
    sid = await client.new_session()

    first = asyncio.create_task(client.post(f"/sessions/{sid}/messages", json={"text": "one"}))
    await asyncio.wait_for(started.wait(), timeout=5)

    second = await client.post(f"/sessions/{sid}/messages", json={"text": "two"})
    assert second.status_code == 409

    release.set()
    assert (await first).status_code == 200
    # The lock is released after the run, so the session takes the next message.
    again = await client.post(f"/sessions/{sid}/messages", json={"text": "three"})
    assert again.status_code == 200
