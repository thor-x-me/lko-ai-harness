"""MCP catalog and user-added servers, with the MCP connection replaced by a fake loader."""

import json
import uuid

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from harness.agent import AgentRuntime, build_graph
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import AgentConfig, HarnessConfig
from harness.db import SessionLocal
from harness.identity import Identity, current_identity
from harness.policy import PolicyGate, Verdict
from harness.security import encrypt
from harness.storage import AuditLog, Credential, User, UserMcpServer
from harness.tools import ToolRegistry
from harness.tools import mcp as mcp_mod
from harness.tools.mcp import McpTools, check_url, fill_credentials, parse_catalog
from harness.tools.registry import register
from tests.test_agent import ScriptedRouter, call

PUBLIC_URL = "https://1.1.1.1/mcp"  # literal IP: check_url needs no DNS


@pytest.fixture
def loads(monkeypatch):
    """Replace the MCP connection: each server offers one `search` tool. URLs ending
    in /down fail. Yields the list of (server, connection) loads."""
    seen: list[tuple[str, dict]] = []

    async def fake_load(name, connection):
        seen.append((name, connection))
        if connection.get("url", "").endswith("/down"):
            raise ConnectionError("server is down")

        @tool
        def search(q: str) -> str:
            """Search."""
            return f"{name} found {q}"

        return [search]

    monkeypatch.setattr(mcp_mod, "load_server_tools", fake_load)
    return seen


async def _new_user() -> User:
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(u)
        await db.commit()
        return u


@pytest.fixture
async def user():
    u = await _new_user()
    yield u
    async with SessionLocal() as db:
        await db.execute(delete(AuditLog).where(AuditLog.user_id == u.id))
        await db.execute(delete(User).where(User.id == u.id))  # cascades credentials, servers
        await db.commit()


@pytest.fixture
def cred_name():
    """A credential name no real data uses; shared rows with it are removed afterwards."""
    name = f"TEST_TOKEN_{uuid.uuid4().hex[:8].upper()}"
    yield name


@pytest.fixture
async def shared_cleanup(cred_name):
    yield
    async with SessionLocal() as db:
        await db.execute(delete(Credential).where(Credential.name == cred_name))
        await db.commit()


def make_cfg(cred_name="TOKEN", **custom) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "models": {"default": "fake/model"},
            "mcp_servers": {
                "shared": {"transport": "streamable_http", "url": PUBLIC_URL},
                "svc": {
                    "title": "Service",
                    "description": "per-user service",
                    "transport": "streamable_http",
                    "url": PUBLIC_URL,
                    "headers": {"Authorization": f"Bearer ${{cred:{cred_name}}}"},
                },
            },
            "custom_mcp_servers": custom,
        }
    )


async def add_server(user_id, name, url=PUBLIC_URL, enabled=True, headers=None):
    async with SessionLocal() as db:
        db.add(
            UserMcpServer(
                user_id=user_id,
                name=name,
                transport="streamable_http",
                url=url,
                headers_ciphertext=encrypt(json.dumps(headers)) if headers else None,
                enabled=enabled,
            )
        )
        await db.commit()


def ids(tools):
    return sorted(t.id for t in tools)


# --- catalog parsing ---------------------------------------------------------------


def test_catalog_splits_shared_and_per_user_entries():
    catalog = parse_catalog(make_cfg().mcp_servers)
    assert not catalog["shared"].per_user
    assert catalog["svc"].credentials == ("TOKEN",)
    assert catalog["svc"].title == "Service"
    assert "title" not in catalog["svc"].connection  # metadata never reaches the MCP client


def test_fill_credentials_replaces_placeholders_only():
    conn = {"url": "https://x", "headers": {"Authorization": "Bearer ${cred:T}", "X": "${cred:T}!"}}
    assert fill_credentials(conn, {"T": "abc"}) == {
        "url": "https://x",
        "headers": {"Authorization": "Bearer abc", "X": "abc!"},
    }


def test_env_expansion_leaves_cred_placeholders_alone(tmp_path):
    from harness.config import load_harness_config

    path = tmp_path / "h.yaml"
    path.write_text(
        "models: {default: a/b}\n"
        "mcp_servers:\n  s: {url: 'https://x', headers: {A: 'Bearer ${cred:TOKEN}'}}\n"
    )
    assert load_harness_config(path).mcp_servers["s"]["headers"]["A"] == "Bearer ${cred:TOKEN}"


# --- URL guard ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/mcp",
        "http://localhost/mcp",
        "http://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/mcp",
        "https://[::1]/mcp",
        "https://[::ffff:127.0.0.1]/mcp",
        "ftp://1.1.1.1/mcp",
        "not a url",
    ],
)
async def test_check_url_refuses_non_public_targets(url):
    with pytest.raises(ValueError):
        await check_url(url, allow_private=False)


async def test_check_url_allows_public_and_opt_in_private():
    await check_url(PUBLIC_URL, allow_private=False)
    await check_url("http://127.0.0.1:8000/mcp", allow_private=True)


# --- per-user resolution -------------------------------------------------------------


async def test_catalog_credentials_user_beats_shared_beats_env(
    user, cred_name, shared_cleanup, loads, monkeypatch
):
    mcp = McpTools(ToolRegistry(), make_cfg(cred_name), SessionLocal)

    assert "svc.search" not in ids(await mcp.tools_for(user.id))  # not connected yet

    monkeypatch.setenv(cred_name, "from-env")
    assert "svc.search" in ids(await mcp.tools_for(user.id))
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer from-env"}

    async with SessionLocal() as db:
        db.add(Credential(user_id=None, name=cred_name, ciphertext=encrypt("shared")))
        await db.commit()
    await mcp.tools_for(user.id)
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer shared"}

    async with SessionLocal() as db:
        db.add(Credential(user_id=user.id, name=cred_name, ciphertext=encrypt("mine")))
        await db.commit()
    await mcp.tools_for(user.id)
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer mine"}


async def test_users_own_servers_are_private_cached_and_filtered(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "notes", headers={"Authorization": "Bearer n"})
    await add_server(user.id, "old", enabled=False)
    await add_server(user.id, "local")  # reserved name: never loaded

    tools = await mcp.tools_for(user.id)
    assert ids(tools) == ["notes.search"]
    assert tools[0].user_added
    assert loads == [
        (
            "notes",
            {
                "transport": "streamable_http",
                "url": PUBLIC_URL,
                "headers": {"Authorization": "Bearer n"},
            },
        )
    ]

    await mcp.tools_for(user.id)
    assert len(loads) == 1  # cached

    mcp.forget(user.id, "notes")
    await mcp.tools_for(user.id)
    assert len(loads) == 2

    other = await _new_user()
    try:
        assert ids(await mcp.tools_for(other.id)) == []
    finally:
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.id == other.id))
            await db.commit()


async def test_failing_server_is_skipped_reported_and_not_retried_at_once(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "flaky", url=f"{PUBLIC_URL}/down")

    assert await mcp.tools_for(user.id) == []
    assert "down" in mcp.last_error(user.id, "flaky")
    await mcp.tools_for(user.id)
    assert len(loads) == 1


async def test_custom_servers_switched_off_are_ignored(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(enabled=False), SessionLocal)
    await add_server(user.id, "notes")
    assert await mcp.tools_for(user.id) == []


async def test_user_added_url_is_checked_when_loaded(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "sneaky", url="http://127.0.0.1:9/mcp")
    assert await mcp.tools_for(user.id) == []
    assert loads == []
    assert "non-public" in mcp.last_error(user.id, "sneaky")


# --- policy --------------------------------------------------------------------------


@tool
def search(q: str) -> str:
    """Search."""
    return f"found {q}"


def test_user_added_tools_skip_grants_but_not_approval():
    cfg = HarnessConfig.model_validate(
        {
            "switches": {"access_control": True},
            "models": {"default": "x/y"},
            "custom_mcp_servers": {"require_approval": True},
        }
    )
    gate = PolicyGate(cfg, SessionLocal)
    mine = register("notes", search, user_added=True)
    catalog = register("svc", search)

    assert gate.visible([mine, catalog], [], is_admin=False) == [mine]
    assert gate.check(catalog, {}, [], is_admin=False) is Verdict.DENY
    assert gate.check(mine, {}, [], is_admin=False) is Verdict.NEEDS_APPROVAL


# --- agent loop ----------------------------------------------------------------------


class StaticTools:
    def __init__(self, tools):
        self.tools = tools

    async def tools_for(self, _user_id):
        return self.tools


async def test_per_user_tool_runs_through_the_graph(user):
    """The tool isn't in the compiled ToolNode; the gate hands it over per run."""
    cfg = HarnessConfig.model_validate(
        {"switches": {"access_control": True}, "models": {"default": "fake/model"}}
    )
    gate = PolicyGate(cfg, SessionLocal)
    router = ScriptedRouter([call("notes__search", q="todo"), AIMessage(content="Found it.")])
    graph = build_graph(
        router=router,
        registry=ToolRegistry(),
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(),
        checkpointer=InMemorySaver(),
    )
    rt = AgentRuntime(
        graph, gate, StaticTools([register("notes", search, user_added=True)]), max_steps=5
    )
    async with SessionLocal() as db:
        from harness.storage import AgentSession

        s = AgentSession(user_id=user.id)
        db.add(s)
        await db.commit()

    who = Identity(user_id=user.id, username=user.username, is_admin=False)
    result = await rt.send(who, s.id, "find todo")

    assert router.seen_tools[0] == ["notes__search"]
    assert result.reply == "Found it."
    assert result.messages[-2].content == "found todo"
    async with SessionLocal() as db:
        rows = await db.scalars(select(AuditLog).where(AuditLog.user_id == user.id))
        assert [(r.tool, r.decision) for r in rows] == [("notes.search", "allowed")]


# --- API -----------------------------------------------------------------------------


@pytest.fixture
async def client(user, cred_name, loads):
    cfg = make_cfg(cred_name, max_per_user=2)
    registry = ToolRegistry()
    mcp = McpTools(registry, cfg, SessionLocal)
    gate = PolicyGate(cfg, SessionLocal)
    app.state.harness = Harness(runtime=None, registry=registry, gate=gate, mcp=mcp)  # type: ignore[arg-type]
    app.dependency_overrides[current_identity] = lambda: Identity(
        user_id=user.id, username=user.username, is_admin=False
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    del app.state.harness


async def test_api_add_list_update_delete_own_server(client):
    r = await client.post(
        "/mcp/servers",
        json={"name": "notes", "url": PUBLIC_URL, "headers": {"Authorization": "Bearer s3cret"}},
    )
    assert r.status_code == 201, r.text
    assert r.json() == {"server": "notes", "tools": ["notes.search"]}

    r = await client.get("/mcp/servers")
    assert r.json()[0]["header_names"] == ["Authorization"]
    assert "s3cret" not in r.text

    r = await client.get("/tools")
    assert [t["id"] for t in r.json()] == ["notes.search"]

    assert (
        await client.post("/mcp/servers", json={"name": "notes", "url": PUBLIC_URL})
    ).status_code == 409

    r = await client.patch("/mcp/servers/notes", json={"enabled": False})
    assert r.json()["enabled"] is False
    assert (await client.get("/tools")).json() == []

    assert (await client.delete("/mcp/servers/notes")).status_code == 204
    assert (await client.get("/mcp/servers")).json() == []


async def test_api_refuses_reserved_private_unreachable_and_over_limit(client):
    post = lambda **b: client.post("/mcp/servers", json={"url": PUBLIC_URL, **b})  # noqa: E731
    assert (await post(name="svc")).status_code == 409  # a catalog key
    assert (await post(name="Bad_Name")).status_code == 422
    assert (await post(name="x", url="http://127.0.0.1:9/mcp")).status_code == 422
    assert (await post(name="x", transport="stdio")).status_code == 422
    r = await post(name="x", url=f"{PUBLIC_URL}/down")
    assert r.status_code == 422 and "down" in r.json()["detail"]
    assert (await client.get("/mcp/servers")).json() == []  # nothing saved on failure

    assert (await post(name="a")).status_code == 201
    assert (await post(name="b")).status_code == 201
    assert (await post(name="c")).status_code == 403  # max_per_user=2


async def test_api_connect_and_disconnect_catalog_server(client, cred_name, loads):
    r = await client.get("/mcp/catalog")
    by_key = {e["key"]: e for e in r.json()}
    assert by_key["shared"]["connected"] and by_key["shared"]["credentials"] == []
    assert by_key["svc"] == {
        "key": "svc",
        "title": "Service",
        "description": "per-user service",
        "credentials": [cred_name],
        "connected": False,
    }

    assert (
        await client.put("/mcp/catalog/svc/credentials", json={"values": {}})
    ).status_code == 422
    assert (
        await client.put("/mcp/catalog/svc/credentials", json={"values": {"OTHER": "x"}})
    ).status_code == 422

    r = await client.put("/mcp/catalog/svc/credentials", json={"values": {cred_name: "tok"}})
    assert r.json() == {"server": "svc", "tools": ["svc.search"]}
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer tok"}
    assert {e["key"]: e for e in (await client.get("/mcp/catalog")).json()}["svc"]["connected"]
    assert "svc.search" in [t["id"] for t in (await client.get("/tools")).json()]

    assert (await client.delete("/mcp/catalog/svc/credentials")).status_code == 204
    assert not {e["key"]: e for e in (await client.get("/mcp/catalog")).json()}["svc"]["connected"]
