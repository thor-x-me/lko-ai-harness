"""MCP catalog and user-added servers, with the MCP connection replaced by a fake loader."""

import json
import uuid
from dataclasses import replace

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
from harness.identity import Identity, _identity, current_identity
from harness.policy import PolicyGate, Verdict
from harness.security import encrypt
from harness.storage import AgentSession, AuditLog, Credential, User, UserMcpServer
from harness.tools import ToolRegistry
from harness.tools import mcp as mcp_mod
from harness.tools.mcp import McpTools, check_url, fill_credentials, parse_catalog
from harness.tools.netguard import public_http_client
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


def make_cfg(cred_name="TOKEN", access_control=False, multi_user=False, **custom) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "switches": {"access_control": access_control, "multi_user": multi_user},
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

    # Not connected yet.
    assert "svc.search" not in ids(await mcp.tools_for(user.id, own_servers=True))

    monkeypatch.setenv(cred_name, "from-env")
    assert "svc.search" in ids(await mcp.tools_for(user.id, own_servers=True))
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer from-env"}

    async with SessionLocal() as db:
        db.add(Credential(user_id=None, name=cred_name, ciphertext=encrypt("shared")))
        await db.commit()
    await mcp.tools_for(user.id, own_servers=True)
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer shared"}

    async with SessionLocal() as db:
        db.add(Credential(user_id=user.id, name=cred_name, ciphertext=encrypt("mine")))
        await db.commit()
    await mcp.tools_for(user.id, own_servers=True)
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer mine"}


async def test_multi_user_ignores_env_credentials_but_uses_shared_ones(
    user, cred_name, shared_cleanup, loads, monkeypatch, caplog
):
    monkeypatch.setenv(cred_name, "operator-token")
    with caplog.at_level("WARNING", logger="harness.tools.mcp"):
        mcp = McpTools(ToolRegistry(), make_cfg(cred_name, multi_user=True), SessionLocal)
    assert cred_name in caplog.text and "not used" in caplog.text
    assert mcp.ignored_env_credentials() == [cred_name]

    # The operator's token in the environment does not connect anyone.
    assert "svc.search" not in ids(await mcp.tools_for(user.id, own_servers=True))
    async with SessionLocal() as db:
        assert await mcp.resolve_credentials(db, user.id, {cred_name}) == {}

    # A shared credential, set on purpose by an admin, does.
    async with SessionLocal() as db:
        db.add(Credential(user_id=None, name=cred_name, ciphertext=encrypt("shared")))
        await db.commit()
    assert "svc.search" in ids(await mcp.tools_for(user.id, own_servers=True))
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer shared"}

    # The user's own beats it.
    async with SessionLocal() as db:
        db.add(Credential(user_id=user.id, name=cred_name, ciphertext=encrypt("mine")))
        await db.commit()
        assert await mcp.resolve_credentials(db, user.id, {cred_name}) == {
            cred_name: ("mine", "own")
        }


def test_single_user_reports_no_ignored_env_credentials(cred_name, monkeypatch):
    monkeypatch.setenv(cred_name, "token")
    mcp = McpTools(ToolRegistry(), make_cfg(cred_name), SessionLocal)
    assert mcp.ignored_env_credentials() == []


async def test_users_own_servers_are_private_cached_and_filtered(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "notes", headers={"Authorization": "Bearer n"})
    await add_server(user.id, "old", enabled=False)
    await add_server(user.id, "local")  # reserved name: never loaded

    tools = await mcp.tools_for(user.id, own_servers=True)
    assert ids(tools) == ["notes.search"]
    assert tools[0].user_added
    assert loads == [
        (
            "notes",
            {
                "transport": "streamable_http",
                "url": PUBLIC_URL,
                "headers": {"Authorization": "Bearer n"},
                # Connections check each address they connect to (DNS rebinding).
                "httpx_client_factory": public_http_client,
            },
        )
    ]

    await mcp.tools_for(user.id, own_servers=True)
    assert len(loads) == 1  # cached

    mcp.forget(user.id, "notes")
    await mcp.tools_for(user.id, own_servers=True)
    assert len(loads) == 2

    other = await _new_user()
    try:
        assert ids(await mcp.tools_for(other.id, own_servers=True)) == []
    finally:
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.id == other.id))
            await db.commit()


async def test_failing_server_is_skipped_reported_and_not_retried_at_once(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "flaky", url=f"{PUBLIC_URL}/down")

    assert await mcp.tools_for(user.id, own_servers=True) == []
    assert "down" in mcp.last_error(user.id, "flaky")
    await mcp.tools_for(user.id, own_servers=True)
    assert len(loads) == 1


async def test_custom_servers_switched_off_are_ignored(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(enabled=False), SessionLocal)
    await add_server(user.id, "notes")
    assert await mcp.tools_for(user.id, own_servers=True) == []


async def test_user_added_url_is_checked_when_loaded(user, loads):
    mcp = McpTools(ToolRegistry(), make_cfg(), SessionLocal)
    await add_server(user.id, "sneaky", url="http://127.0.0.1:9/mcp")
    assert await mcp.tools_for(user.id, own_servers=True) == []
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

    assert gate.visible([mine, catalog], [], is_admin=False, own_servers=True) == [mine]
    assert gate.check(catalog, {}, [], is_admin=False) is Verdict.DENY
    assert gate.check(mine, {}, [], is_admin=False, own_servers=True) is Verdict.NEEDS_APPROVAL


def test_who_may_use_their_own_servers():
    def gate(access_control, enabled=True):
        cfg = HarnessConfig.model_validate(
            {
                "switches": {"access_control": access_control},
                "models": {"default": "x/y"},
                "custom_mcp_servers": {"enabled": enabled},
            }
        )
        return PolicyGate(cfg, SessionLocal)

    # access_control off: everyone. On: admins and users with the permission.
    assert gate(False).own_servers_allowed(is_admin=False, can_add_mcp_servers=False)
    assert not gate(True).own_servers_allowed(is_admin=False, can_add_mcp_servers=False)
    assert gate(True).own_servers_allowed(is_admin=False, can_add_mcp_servers=True)
    assert gate(True).own_servers_allowed(is_admin=True, can_add_mcp_servers=False)
    # The feature switched off beats everything, admins included.
    assert not gate(False, enabled=False).own_servers_allowed(True, True)


def test_own_server_tools_are_hidden_and_denied_without_the_permission():
    for access_control in (False, True):
        cfg = HarnessConfig.model_validate(
            {"switches": {"access_control": access_control}, "models": {"default": "x/y"}}
        )
        gate = PolicyGate(cfg, SessionLocal)
        mine = register("notes", search, user_added=True)
        # Admins too: the permission is computed per user before it reaches the gate.
        for is_admin in (False, True):
            assert gate.visible([mine], [], is_admin=is_admin, own_servers=False) == []
            assert gate.check(mine, {}, [], is_admin=is_admin, own_servers=False) is Verdict.DENY


# --- agent loop ----------------------------------------------------------------------


class StaticTools:
    def __init__(self, tools):
        self.tools = tools

    async def tools_for(self, _user_id, *, own_servers):
        return self.tools


async def _run_own_tool(user, *, can_add):
    """Run a turn where the model calls a tool from the user's own server."""
    cfg = HarnessConfig.model_validate(
        {"switches": {"access_control": True}, "models": {"default": "fake/model"}}
    )
    gate = PolicyGate(cfg, SessionLocal)
    router = ScriptedRouter([call("notes__search", q="todo"), AIMessage(content="Done.")])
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
        s = AgentSession(user_id=user.id)
        db.add(s)
        await db.commit()

    who = Identity(user.id, user.username, is_admin=False, can_add_mcp_servers=can_add)
    result = await rt.send(who, s.id, "find todo")
    async with SessionLocal() as db:
        rows = await db.scalars(select(AuditLog).where(AuditLog.user_id == user.id))
        audit = [(r.tool, r.decision) for r in rows]
    return router, result, audit


async def test_per_user_tool_runs_through_the_graph(user):
    """The tool isn't in the compiled ToolNode; the gate hands it over per run."""
    router, result, audit = await _run_own_tool(user, can_add=True)
    assert router.seen_tools[0] == ["notes__search"]
    assert result.reply == "Done."
    assert result.messages[-2].content == "found todo"
    assert audit == [("notes.search", "allowed")]


async def test_own_server_tool_is_blocked_without_the_permission(user):
    # The model calls it anyway; the gate refuses at execution.
    router, result, audit = await _run_own_tool(user, can_add=False)
    assert router.seen_tools[0] == []
    assert result.messages[-2].status == "error"
    assert audit == [("notes.search", "denied")]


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
    assert r.json() == {"server": "notes", "tools": ["notes.search"], "authorization_url": None}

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
        "oauth": False,
        "uses_shared_credentials": False,
    }

    assert (
        await client.put("/mcp/catalog/svc/credentials", json={"values": {}})
    ).status_code == 422
    assert (
        await client.put("/mcp/catalog/svc/credentials", json={"values": {"OTHER": "x"}})
    ).status_code == 422

    r = await client.put("/mcp/catalog/svc/credentials", json={"values": {cred_name: "tok"}})
    assert r.json() == {"server": "svc", "tools": ["svc.search"], "authorization_url": None}
    assert loads[-1][1]["headers"] == {"Authorization": "Bearer tok"}
    assert {e["key"]: e for e in (await client.get("/mcp/catalog")).json()}["svc"]["connected"]
    assert "svc.search" in [t["id"] for t in (await client.get("/tools")).json()]

    assert (await client.delete("/mcp/catalog/svc/credentials")).status_code == 204
    assert not {e["key"]: e for e in (await client.get("/mcp/catalog")).json()}["svc"]["connected"]


# --- per-user permission to add MCP servers (access_control on) -----------------------


@pytest.fixture
async def locked(user, cred_name, loads):
    """A client with access_control on, acting as `user` as stored in the database (so
    permission changes apply on the next request). Set `as_admin[0]` to act as admin."""
    cfg = make_cfg(cred_name, access_control=True)
    registry = ToolRegistry()
    mcp = McpTools(registry, cfg, SessionLocal)
    gate = PolicyGate(cfg, SessionLocal)
    app.state.harness = Harness(runtime=None, registry=registry, gate=gate, mcp=mcp)  # type: ignore[arg-type]
    as_admin = [False]

    async def who() -> Identity:
        async with SessionLocal() as db:
            me = _identity(await db.get(User, user.id))
        return replace(me, is_admin=True) if as_admin[0] else me

    app.dependency_overrides[current_identity] = who
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        c.as_admin = as_admin  # type: ignore[attr-defined]
        yield c
    app.dependency_overrides.clear()
    del app.state.harness


async def test_adding_servers_needs_the_permission_and_revoking_switches_them_off(locked, user):
    async def as_admin(fn):
        locked.as_admin[0] = True
        try:
            return await fn()
        finally:
            locked.as_admin[0] = False

    def grant(value):
        url = f"/admin/users/{user.id}"
        return as_admin(lambda: locked.patch(url, json={"can_add_mcp_servers": value}))

    new = {"name": "notes", "url": PUBLIC_URL}
    assert (await locked.get("/me")).json()["may_add_mcp_servers"] is False
    r = await locked.post("/mcp/servers", json=new)
    assert r.status_code == 403 and "ask an admin" in r.json()["detail"]
    assert (await locked.get("/mcp/servers")).json() == []

    r = await grant(True)
    assert r.status_code == 200 and r.json()["can_add_mcp_servers"] is True
    assert (await locked.get("/me")).json()["may_add_mcp_servers"] is True
    assert (await locked.post("/mcp/servers", json=new)).status_code == 201
    assert "notes.search" in [t["id"] for t in (await locked.get("/tools")).json()]

    await grant(False)
    assert "notes.search" not in [t["id"] for t in (await locked.get("/tools")).json()]
    assert (await locked.patch("/mcp/servers/notes", json={"enabled": True})).status_code == 403
    # Still listed, and the user can still remove it.
    assert [s["name"] for s in (await locked.get("/mcp/servers")).json()] == ["notes"]
    assert (await locked.delete("/mcp/servers/notes")).status_code == 204


async def test_admin_user_endpoints(locked, user):
    assert (await locked.get("/admin/users")).status_code == 403
    locked.as_admin[0] = True
    listed = {u["username"]: u for u in (await locked.get("/admin/users")).json()}
    assert listed[user.username]["can_add_mcp_servers"] is False

    missing = await locked.patch(f"/admin/users/{uuid.uuid4()}", json={"is_admin": True})
    assert missing.status_code == 404
    # The test identity is `user` acting as admin, so this is removing your own role.
    own = await locked.patch(f"/admin/users/{user.id}", json={"is_admin": False})
    assert own.status_code == 400

    name = f"test-{uuid.uuid4().hex[:8]}"
    body = {"username": name, "password": "pw", "can_add_mcp_servers": True}
    r = await locked.post("/admin/users", json=body)
    try:
        assert r.status_code == 201
        assert (await locked.post("/admin/users", json=body)).status_code == 409
        listed = {u["username"]: u for u in (await locked.get("/admin/users")).json()}
        assert listed[name]["can_add_mcp_servers"] is True
    finally:
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.username == name))
            await db.commit()


async def test_admin_shares_a_credential_and_catalog_says_so(
    locked, user, cred_name, shared_cleanup
):
    def svc(entries):
        return {e["key"]: e for e in entries}["svc"]

    assert svc((await locked.get("/mcp/catalog")).json())["connected"] is False
    assert (
        await locked.put(f"/admin/credentials/{cred_name}", json={"value": "x"})
    ).status_code == 403

    locked.as_admin[0] = True
    r = await locked.put(f"/admin/credentials/{cred_name}", json={"value": "team-token"})
    assert r.status_code == 204
    assert cred_name in (await locked.get("/admin/credentials")).json()
    locked.as_admin[0] = False

    entry = svc((await locked.get("/mcp/catalog")).json())
    assert entry["connected"] is True and entry["uses_shared_credentials"] is True

    # Connecting with their own credential: no longer shared.
    r = await locked.put("/mcp/catalog/svc/credentials", json={"values": {cred_name: "mine"}})
    assert r.status_code == 200
    entry = svc((await locked.get("/mcp/catalog")).json())
    assert entry["connected"] is True and entry["uses_shared_credentials"] is False

    locked.as_admin[0] = True
    assert (await locked.delete(f"/admin/credentials/{cred_name}")).status_code == 204
    assert (await locked.delete(f"/admin/credentials/{cred_name}")).status_code == 404
