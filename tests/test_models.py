"""Per-user and per-session model choice."""

import uuid

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete

from harness.agent import AgentRuntime, build_graph
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import AgentConfig, HarnessConfig, ModelsConfig
from harness.db import SessionLocal
from harness.identity import _identity, current_identity
from harness.llm import ModelChoices, ModelRouter
from harness.policy import PolicyGate
from harness.storage import AgentSession, Usage, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools
from tests.test_agent import ScriptedRouter

MODELS = {
    "default": "openrouter/anthropic/claude-sonnet-5.5",
    "allowed": ["openrouter/*", "openai/gpt-5*"],
    "providers": {
        "openrouter": {"kind": "openai_compatible", "base_url": "http://x/v1", "api_key": "k"},
        "openai": {"kind": "openai", "api_key": "k"},
    },
}


def choices(**overrides) -> ModelChoices:
    return ModelChoices(ModelsConfig.model_validate({**MODELS, **overrides}))


# --- rules ------------------------------------------------------------------------


def test_allowed_models():
    c = choices()
    assert c.allowed("openrouter/anthropic/claude-sonnet-5.5")  # the default
    assert c.allowed("openrouter/openai/gpt-5.6-terra")
    assert c.allowed("openai/gpt-5.2")
    assert not c.allowed("openai/o9")  # provider known, model not in allowed
    assert not c.allowed("anthropic/claude-opus-5-5")  # provider not configured
    assert not c.allowed("no-slash")


def test_only_the_default_when_nothing_is_allowed():
    c = choices(allowed=[])
    assert c.allowed(c.default)
    assert not c.allowed("openrouter/openai/gpt-5.6-terra")


def test_resolve_takes_the_first_allowed_preference():
    c = choices()
    assert c.resolve("openai/gpt-5.2", "openrouter/x/y") == "openai/gpt-5.2"
    assert c.resolve(None, "openrouter/x/y") == "openrouter/x/y"
    # A choice the admin has since disallowed falls back to the next, then the default.
    assert c.resolve("openai/o9", "openrouter/x/y") == "openrouter/x/y"
    assert c.resolve("openai/o9", None) == c.default
    assert c.resolve() == c.default


def test_router_builds_each_model_once():
    router = ModelRouter(ModelsConfig.model_validate(MODELS))
    a = router.model("openrouter/openai/gpt-5.6-terra")
    assert router.model("openrouter/openai/gpt-5.6-terra") is a
    assert a.model_name == "openai/gpt-5.6-terra"
    assert router.with_tools([], None) is router.primary  # no fallback configured
    assert router.with_tools([], "openrouter/openai/gpt-5.6-terra") is a


def test_router_skips_fallback_when_the_choice_is_the_fallback():
    router = ModelRouter(ModelsConfig.model_validate({**MODELS, "fallback": "openai/gpt-5.2"}))
    assert router.with_tools([], "openai/gpt-5.2") is router.model("openai/gpt-5.2")
    assert hasattr(router.with_tools([], None), "fallbacks")


# --- in a run ---------------------------------------------------------------------


def make_runtime(script):
    cfg = HarnessConfig.model_validate({"models": MODELS})
    gate = PolicyGate(cfg, SessionLocal)
    router = ScriptedRouter(script)
    graph = build_graph(
        router=router,
        registry=ToolRegistry(),
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(),
        checkpointer=InMemorySaver(),
    )
    mcp = McpTools(ToolRegistry(), cfg, SessionLocal)
    models = ModelChoices(cfg.models)
    rt = AgentRuntime(graph, gate, mcp, max_steps=5, models=models)
    return rt, router, gate, mcp, models


async def test_session_beats_user_beats_default(user):
    who, sid = user
    rt, router, *_ = make_runtime([AIMessage(content="ok")] * 4)

    assert (await rt.send(who, sid, "hi")).model == MODELS["default"]
    who = who.__class__(**{**who.__dict__, "model": "openai/gpt-5.2"})
    assert (await rt.send(who, sid, "hi")).model == "openai/gpt-5.2"
    result = await rt.send(who, sid, "hi", model="openrouter/openai/gpt-5.6-terra")
    assert result.model == "openrouter/openai/gpt-5.6-terra"
    # A stored choice that is no longer allowed falls back.
    assert (await rt.send(who, sid, "hi", model="openai/o9")).model == "openai/gpt-5.2"

    assert router.models == [
        MODELS["default"],
        "openai/gpt-5.2",
        "openrouter/openai/gpt-5.6-terra",
        "openai/gpt-5.2",
    ]


async def test_stream_reports_the_model(user):
    who, sid = user
    rt, *_ = make_runtime([AIMessage(content="ok")])
    events = [e async for e in rt.stream(who, sid, "hi", model="openai/gpt-5.2")]
    assert events[0].data["model"] == "openai/gpt-5.2"
    assert events[-1].type == "done" and events[-1].data["model"] == "openai/gpt-5.2"


# --- API --------------------------------------------------------------------------


@pytest.fixture
async def api():
    """A client acting as a fresh user read from the database on each request."""
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(u)
        await db.commit()
    rt, router, gate, mcp, models = make_runtime([AIMessage(content="ok")] * 3)
    app.state.harness = Harness(
        runtime=rt, registry=mcp.registry, gate=gate, mcp=mcp, models=models
    )

    async def who():
        async with SessionLocal() as db:
            return _identity(await db.get(User, u.id))

    app.dependency_overrides[current_identity] = who
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c, router
    app.dependency_overrides.clear()
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(Usage).where(Usage.user_id == u.id))
        await db.execute(delete(User).where(User.id == u.id))  # cascades sessions
        await db.commit()


async def test_api_model_choice(api):
    client, router = api
    assert (await client.get("/models")).json() == {
        "default": MODELS["default"],
        "allowed": MODELS["allowed"],
    }

    me = (await client.get("/me")).json()
    assert me["model"] is None and me["effective_model"] == MODELS["default"]

    r = await client.put("/me/model", json={"model": "openai/o9"})
    assert r.status_code == 422 and "GET /models" in r.json()["detail"]
    r = await client.put("/me/model", json={"model": "openai/gpt-5.2"})
    assert r.json()["model"] == "openai/gpt-5.2"
    assert r.json()["effective_model"] == "openai/gpt-5.2"

    assert (await client.post("/sessions", json={"model": "openai/o9"})).status_code == 422
    r = await client.post("/sessions", json={"title": "t", "model": "openrouter/x/y"})
    sid = r.json()["id"]
    assert r.json()["model"] == "openrouter/x/y"

    r = await client.post(f"/sessions/{sid}/messages", json={"text": "hi"})
    assert r.json()["model"] == "openrouter/x/y"

    # Renaming leaves the model alone; model null goes back to the user's default.
    r = await client.patch(f"/sessions/{sid}", json={"title": "renamed"})
    assert r.json() == {"id": sid, "title": "renamed", "model": "openrouter/x/y"}
    assert (await client.patch(f"/sessions/{sid}", json={"model": "nope/x"})).status_code == 422
    r = await client.patch(f"/sessions/{sid}", json={"model": None})
    assert r.json()["model"] is None
    r = await client.post(f"/sessions/{sid}/messages", json={"text": "hi"})
    assert r.json()["model"] == "openai/gpt-5.2"

    assert router.models == ["openrouter/x/y", "openai/gpt-5.2"]
    async with SessionLocal() as db:
        assert (await db.get(AgentSession, uuid.UUID(sid))).title == "renamed"
