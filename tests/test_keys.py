"""Users' own model-provider API keys (bring your own key)."""

import asyncio
import uuid

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from harness import llm
from harness.agent import AgentRuntime, MissingApiKey, build_graph
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import AgentConfig, HarnessConfig, ModelsConfig
from harness.db import SessionLocal
from harness.identity import _identity, current_identity
from harness.keys import UserKeys, credential_name
from harness.llm import ModelChoices, ModelRouter
from harness.policy import PolicyGate
from harness.security import encrypt
from harness.storage import Credential, Usage, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools
from tests.test_agent import ScriptedRouter

MODELS = {
    "default": "shared/a",
    "allowed": ["shared/*", "paid/*", "fixed/*"],
    "providers": {
        # The operator's key, or the user's own if they add one.
        "shared": {
            "kind": "openai_compatible",
            "base_url": "http://x/v1",
            "api_key": "operator",
            "byok": "optional",
        },
        # Users must bring their own; the operator has none.
        "paid": {"kind": "openai_compatible", "base_url": "http://y/v1", "byok": "required"},
        # The operator's key only.
        "fixed": {"kind": "openai_compatible", "base_url": "http://z/v1", "api_key": "op2"},
    },
}


def cfg(**overrides) -> ModelsConfig:
    return ModelsConfig.model_validate({**MODELS, **overrides})


def key_of(client) -> str:
    return client.openai_api_key.get_secret_value()


# --- router -----------------------------------------------------------------------


def test_router_uses_the_users_key_only_where_the_provider_allows():
    router = ModelRouter(cfg())
    assert key_of(router.with_tools([], "shared/a")) == "operator"
    assert key_of(router.with_tools([], "shared/a", keys={"shared": "mine"})) == "mine"
    assert key_of(router.with_tools([], "paid/b", keys={"paid": "mine"})) == "mine"
    # byok off: a stored key for that provider is ignored.
    assert key_of(router.with_tools([], "fixed/c", keys={"fixed": "mine"})) == "op2"


def test_router_caches_a_client_per_model_and_key(monkeypatch):
    router = ModelRouter(cfg())
    mine = router.model("shared/a", "mine")
    assert router.model("shared/a", "mine") is mine
    assert router.model("shared/a", "theirs") is not mine
    assert router.model("shared/a") is not mine  # the operator's

    monkeypatch.setattr(llm, "CLIENT_CACHE_SIZE", 2)
    router.model("shared/b", "k1")
    router.model("shared/b", "k2")
    assert len(router._models) == 2  # least recently used dropped
    assert all("mine" not in str(k) for k in router._models)  # keys stored hashed


def test_fallback_never_charges_the_operator_for_a_required_provider():
    router = ModelRouter(cfg(fallback="paid/b"))
    assert not hasattr(router.with_tools([], "shared/a"), "fallbacks")  # no key: none
    with_key = router.with_tools([], "shared/a", keys={"paid": "mine"})
    assert key_of(with_key.fallbacks[0]) == "mine"


def test_required_default_does_not_need_an_operator_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    router = ModelRouter(cfg(default="paid/b"))  # would fail if it built a keyless client
    assert key_of(router.with_tools([], None, keys={"paid": "mine"})) == "mine"


def test_missing_key_only_for_required_providers():
    choices = ModelChoices(cfg())
    assert choices.missing_key("paid/b", {}) == "paid"
    assert choices.missing_key("paid/b", {"paid": "k"}) is None
    assert choices.missing_key("shared/a", {}) is None
    assert choices.missing_key("fixed/c", {}) is None


# --- runs -------------------------------------------------------------------------


async def store_key(user_id, provider, value):
    async with SessionLocal() as db:
        db.add(
            Credential(user_id=user_id, name=credential_name(provider), ciphertext=encrypt(value))
        )
        await db.commit()


def make_runtime(script):
    hcfg = HarnessConfig.model_validate({"models": MODELS})
    gate = PolicyGate(hcfg, SessionLocal)
    router = ScriptedRouter(script)
    graph = build_graph(
        router=router,
        registry=ToolRegistry(),
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(),
        checkpointer=InMemorySaver(),
    )
    mcp = McpTools(ToolRegistry(), hcfg, SessionLocal)
    models, keys = ModelChoices(hcfg.models), UserKeys(hcfg.models, SessionLocal)
    rt = AgentRuntime(graph, gate, mcp, max_steps=5, models=models, keys=keys)
    return rt, router, gate, mcp, models, keys


async def test_user_keys_reach_the_model_and_usage_says_whose(user):
    who, sid = user
    rt, router, *_ = make_runtime([AIMessage(content="ok")] * 2)
    await store_key(who.user_id, "shared", "mine")
    await store_key(who.user_id, "fixed", "ignored")  # byok off: never loaded

    await rt.send(who, sid, "hi")
    await rt.send(who, sid, "hi", model="fixed/c")
    assert router.keys == [{"shared": "mine"}, {"shared": "mine"}]

    async with SessionLocal() as db:
        rows = await db.scalars(select(Usage).where(Usage.session_id == sid).order_by(Usage.id))
        assert [r.own_key for r in rows] == [True, False]
        await db.execute(delete(Usage).where(Usage.session_id == sid))
        await db.commit()


async def test_required_provider_without_a_key_is_refused_before_the_run(user):
    who, sid = user
    rt, router, *_ = make_runtime([AIMessage(content="ok")])
    with pytest.raises(MissingApiKey) as exc:
        await rt.send(who, sid, "hi", model="paid/b")
    assert exc.value.provider == "paid"
    with pytest.raises(MissingApiKey):
        await anext(rt.stream(who, sid, "hi", model="paid/b"))
    assert router.models == []  # the model was never called

    await store_key(who.user_id, "paid", "mine")
    assert (await rt.send(who, sid, "hi", model="paid/b")).model == "paid/b"


def test_context_repr_hides_keys():
    from harness.agent import AgentContext

    ctx = AgentContext(user_id=uuid.uuid4(), session_id=uuid.uuid4(), is_admin=False)
    ctx.api_keys["shared"] = "sk-secret"
    assert "sk-secret" not in repr(ctx)


# --- API --------------------------------------------------------------------------


class Unauthorized(Exception):
    status_code = 401


class FakeChat(BaseChatModel):
    """Stands in for a provider: keys starting with "bad" are rejected (401), "slow"
    never answers, anything else gets a short reply."""

    api_key: str | None = None

    @property
    def _llm_type(self) -> str:
        return "fake-provider"

    def _generate(self, *args, **kwargs):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if (self.api_key or "").startswith("bad"):
            raise Unauthorized("Error code: 401 - invalid api key")
        if self.api_key == "slow":
            await asyncio.sleep(10)
        usage = {"input_tokens": 12, "output_tokens": 1, "total_tokens": 13}
        msg = AIMessage(content="OK", usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture
def made(monkeypatch):
    """Replace the provider clients with FakeChat; yields the list of clients built."""
    calls: list[dict] = []

    def fake_make(provider, model, max_retries, api_key=None, **overrides):
        calls.append({"model": model, "max_retries": max_retries, "key": api_key, **overrides})
        return FakeChat(api_key=api_key or provider.api_key)

    monkeypatch.setattr(llm, "_make", fake_make)
    monkeypatch.setattr(llm, "KEY_CHECK_TIMEOUT", 0.1)
    return calls


@pytest.fixture
async def api(made):
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(u)
        await db.commit()
    rt, _, gate, mcp, models, keys = make_runtime([AIMessage(content="ok")] * 3)
    app.state.harness = Harness(
        runtime=rt,
        registry=mcp.registry,
        gate=gate,
        mcp=mcp,
        models=models,
        keys=keys,
        router=ModelRouter(cfg()),
    )

    async def who():
        async with SessionLocal() as db:
            return _identity(await db.get(User, u.id))

    app.dependency_overrides[current_identity] = who
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c, u
    app.dependency_overrides.clear()
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(Usage).where(Usage.user_id == u.id))
        await db.execute(delete(User).where(User.id == u.id))  # cascades keys, sessions
        await db.commit()


def has_key(r):
    return {k["provider"]: k["has_key"] for k in r.json()}


async def test_api_manage_keys(api):
    client, _ = api
    assert (await client.get("/me/keys")).json() == [
        {"provider": "shared", "byok": "optional", "has_key": False},
        {"provider": "paid", "byok": "required", "has_key": False},
    ]
    put = lambda provider, **b: client.put(f"/me/keys/{provider}", json=b)  # noqa: E731
    assert (await put("fixed", api_key="k", model="fixed/c")).status_code == 404  # byok off
    assert (await put("nope", api_key="k", model="nope/x")).status_code == 404
    assert (await put("paid", api_key="", model="paid/b")).status_code == 422
    assert (await put("paid", api_key="k")).status_code == 422  # no model to test with

    r = await put("paid", api_key="sk-secret", model="paid/b")
    assert r.status_code == 200
    assert r.json() == {
        "provider": "paid",
        "model": "paid/b",
        "input_tokens": 12,
        "output_tokens": 1,
    }
    r = await client.get("/me/keys")
    assert has_key(r) == {"shared": False, "paid": True}
    assert "sk-secret" not in r.text

    assert (await client.delete("/me/keys/paid")).status_code == 204
    assert not has_key(await client.get("/me/keys"))["paid"]


async def test_key_is_tested_with_one_small_call_before_saving(api, made):
    client, user = api
    r = await client.put("/me/keys/paid", json={"api_key": "sk-good", "model": "paid/b"})
    assert r.status_code == 200
    check = made[-1]
    assert check == {"model": "b", "max_retries": 0, "key": "sk-good", "max_tokens": 16}

    async with SessionLocal() as db:
        [row] = await db.scalars(select(Usage).where(Usage.user_id == user.id))
        assert (row.model, row.own_key, row.session_id) == ("paid/b", True, None)
        assert (row.input_tokens, row.output_tokens) == (12, 1)


async def test_rejected_key_is_not_saved(api):
    client, user = api
    r = await client.put("/me/keys/paid", json={"api_key": "bad-key", "model": "paid/b"})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "provider_auth" and body["retryable"] is False
    assert "didn't work with paid/b" in body["detail"] and "invalid api key" in body["detail"]
    assert not has_key(await client.get("/me/keys"))["paid"]
    async with SessionLocal() as db:
        assert list(await db.scalars(select(Usage).where(Usage.user_id == user.id))) == []

    # A bad replacement leaves the working key in place.
    await client.put("/me/keys/paid", json={"api_key": "sk-good", "model": "paid/b"})
    await client.put("/me/keys/paid", json={"api_key": "bad-again", "model": "paid/b"})
    async with SessionLocal() as db:
        assert (await UserKeys(cfg(), SessionLocal).keys_for(user.id)) == {"paid": "sk-good"}


async def test_key_check_timeout_and_bad_model(api):
    client, _ = api
    r = await client.put("/me/keys/paid", json={"api_key": "slow", "model": "paid/b"})
    assert r.status_code == 422
    assert r.json()["code"] == "timeout" and r.json()["retryable"] is True

    r = await client.put("/me/keys/paid", json={"api_key": "k", "model": "shared/a"})
    assert r.status_code == 422 and "not a paid model" in r.json()["detail"]
    r = await client.put("/me/keys/shared", json={"api_key": "k", "model": "shared-x/a"})
    assert r.status_code == 422


async def test_api_missing_key_is_a_clear_422(api):
    client, _ = api
    sid = (await client.post("/sessions", json={"model": "paid/b"})).json()["id"]

    for path in ("messages", "messages/stream"):
        r = await client.post(f"/sessions/{sid}/{path}", json={"text": "hi"})
        assert r.status_code == 422
        assert r.json()["provider"] == "paid"
        assert "PUT /me/keys/paid" in r.json()["detail"]

    await client.put("/me/keys/paid", json={"api_key": "mine", "model": "paid/b"})
    r = await client.post(f"/sessions/{sid}/messages", json={"text": "hi"})
    assert r.status_code == 200 and r.json()["model"] == "paid/b"
