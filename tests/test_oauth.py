"""OAuth for MCP servers, against a fake MCP server and authorization server."""

import asyncio
import base64
import hashlib
import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest
from sqlalchemy import delete, func, select, update

from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import HarnessConfig, McpOAuthConfig
from harness.db import SessionLocal
from harness.identity import (
    API_SCOPE,
    BROWSER_SCOPE,
    Identity,
    current_identity,
    issue_token,
    token_user,
)
from harness.policy import PolicyGate
from harness.security import hash_password
from harness.storage import LoginFailure, McpOAuthPending, McpOAuthToken, User
from harness.tools import ToolRegistry
from harness.tools import mcp as mcp_mod
from harness.tools.mcp import McpTools, check_url, parse_catalog
from harness.tools.oauth import McpOAuth, OAuthError, PresetClient
from tests.test_mcp import loads  # noqa: F401  (fixture)

MCP_URL = "https://1.1.1.1/mcp"  # literal IPs: check_url needs no DNS
ISSUER = "https://8.8.8.8"
REDIRECT = "http://test/oauth/callback"


class FakeProvider:
    """An MCP server at MCP_URL protected by an authorization server at ISSUER."""

    def __init__(self):
        self.issuer = ISSUER  # what the metadata claims
        self.auth_server = ISSUER  # what the protected resource metadata points at
        self.registration = True
        self.auth_methods: list[str] | None = ["client_secret_post"]
        self.registrations = 0
        self.token_requests: list[tuple[dict[str, str], httpx.Headers]] = []
        self.challenges: dict[str, str] = {}  # code -> code_challenge
        self.refresh_tokens = {"rt-1"}
        self.refresh_fails = False
        self.issued = 0
        self.revoked: set[str] = set()  # access tokens the MCP server now refuses
        self.mcp_calls: list[str] = []  # the Authorization header of each MCP request

    def approve(self, authorization_url: str) -> tuple[str, str]:
        """The user approves in the browser: returns (state, code) for the callback."""
        q = parse_qs(urlsplit(authorization_url).query)
        code = f"code-{len(self.challenges)}"
        self.challenges[code] = q["code_challenge"][0]
        return q["state"][0], code

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == MCP_URL and request.method == "POST":
            auth = request.headers.get("authorization", "")
            self.mcp_calls.append(auth)
            if auth.startswith("Bearer at-") and auth.removeprefix("Bearer ") not in self.revoked:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 0, "result": {}})
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": 'Bearer resource_metadata="https://1.1.1.1/.well-known/'
                    'oauth-protected-resource/mcp", scope="repo read"'
                },
            )
        if url == "https://1.1.1.1/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(
                200, json={"resource": MCP_URL, "authorization_servers": [self.auth_server]}
            )
        base = self.auth_server
        if url == f"{base}/.well-known/oauth-authorization-server":
            meta = {
                "issuer": self.issuer,
                "authorization_endpoint": f"{base}/authorize",
                "token_endpoint": f"{base}/token",
                "code_challenge_methods_supported": ["S256"],
                "response_types_supported": ["code"],
            }
            if self.auth_methods is not None:
                meta["token_endpoint_auth_methods_supported"] = self.auth_methods
            if self.registration:
                meta["registration_endpoint"] = f"{base}/register"
            return httpx.Response(200, json=meta)
        if url == f"{base}/register":
            self.registrations += 1
            body = json.loads(request.content)
            assert body["redirect_uris"] == [REDIRECT]
            assert body["grant_types"] == ["authorization_code", "refresh_token"]
            return httpx.Response(
                201,
                json={
                    **body,
                    "client_id": f"cid-{self.registrations}",
                    "client_secret": "csec",
                    "token_endpoint_auth_method": "client_secret_post",
                },
            )
        if url == f"{base}/token":
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.token_requests.append((form, request.headers))
            return self._token(form)
        return httpx.Response(404)

    def _token(self, form: dict[str, str]) -> httpx.Response:
        assert form["resource"] == MCP_URL
        if form["grant_type"] == "authorization_code":
            challenge = self.challenges.pop(form["code"], None)
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            if challenge != base64.urlsafe_b64encode(digest).decode().rstrip("="):
                return httpx.Response(400, json={"error": "invalid_grant"})
            assert form["redirect_uri"] == REDIRECT
            return self._issue("rt-1")
        if form["grant_type"] == "refresh_token":
            if self.refresh_fails or form["refresh_token"] not in self.refresh_tokens:
                return httpx.Response(
                    400, json={"error": "invalid_grant", "error_description": "revoked"}
                )
            self.refresh_tokens.discard(form["refresh_token"])  # rotation
            new = f"rt-{self.issued + 1}"
            self.refresh_tokens.add(new)
            return self._issue(new)
        return httpx.Response(400, json={"error": "unsupported_grant_type"})

    def _issue(self, refresh: str) -> httpx.Response:
        self.issued += 1
        return httpx.Response(
            200,
            json={
                "access_token": f"at-{self.issued}",
                "token_type": "Bearer",
                "expires_in": 3600,
                "refresh_token": refresh,
            },
        )


@pytest.fixture
def provider():
    return FakeProvider()


def make_oauth(provider, **cfg) -> McpOAuth:
    return McpOAuth(
        McpOAuthConfig(**cfg),
        SessionLocal,
        base_url="http://test",
        check_url=lambda url: check_url(url, allow_private=False),
        http=lambda: httpx.AsyncClient(transport=httpx.MockTransport(provider.handle)),
    )


@pytest.fixture
async def owner():
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(u)
        await db.commit()
    yield u
    async with SessionLocal() as db:
        await db.execute(delete(User).where(User.id == u.id))  # cascades the OAuth rows
        await db.commit()


async def connect(oauth, provider, user_id, server="gh", **kw):
    url = (await oauth.start(user_id, server, MCP_URL, **kw)).authorization_url
    return url, await oauth.finish(*provider.approve(url))


async def test_full_flow_discovers_registers_and_exchanges_with_pkce(provider, owner):
    oauth = make_oauth(provider)
    url = (await oauth.start(owner.id, "gh", MCP_URL)).authorization_url

    parts = urlsplit(url)
    q = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{ISSUER}/authorize"
    assert q["response_type"] == "code"
    assert q["client_id"] == "cid-1"
    assert q["redirect_uri"] == REDIRECT
    assert q["code_challenge_method"] == "S256"
    assert q["resource"] == MCP_URL
    assert q["scope"] == "repo read"  # from WWW-Authenticate
    assert len(q["state"]) >= 32

    done = await oauth.finish(*provider.approve(url))
    assert (done.user_id, done.server) == (owner.id, "gh")
    form, _ = provider.token_requests[-1]
    assert form["client_id"] == "cid-1" and form["client_secret"] == "csec"
    assert await oauth.access_token(owner.id, "gh", MCP_URL) == "at-1"

    async with SessionLocal() as db:
        row = await db.scalar(select(McpOAuthToken).where(McpOAuthToken.user_id == owner.id))
    assert b"at-1" not in row.token_ciphertext and b"csec" not in row.client_ciphertext
    assert row.issuer.rstrip("/") == ISSUER and row.resource == MCP_URL
    assert await oauth.connected(owner.id) == {"gh": MCP_URL}


async def test_state_is_single_use_and_expires(provider, owner):
    oauth = make_oauth(provider)
    url = (await oauth.start(owner.id, "gh", MCP_URL)).authorization_url
    state, code = provider.approve(url)
    await oauth.finish(state, code)
    with pytest.raises(OAuthError) as err:
        await oauth.finish(state, code)
    assert err.value.code == "invalid_state"

    url = (await oauth.start(owner.id, "gh", MCP_URL)).authorization_url
    async with SessionLocal() as db:
        await db.execute(
            update(McpOAuthPending)
            .where(McpOAuthPending.user_id == owner.id)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )
        await db.commit()
    with pytest.raises(OAuthError) as err:
        await oauth.finish(*provider.approve(url))
    assert err.value.code == "invalid_state"


async def test_wrong_verifier_is_refused(provider, owner):
    oauth = make_oauth(provider)
    url = (await oauth.start(owner.id, "gh", MCP_URL)).authorization_url
    state, code = provider.approve(url)
    provider.challenges[code] = "not-the-challenge"
    with pytest.raises(OAuthError) as err:
        await oauth.finish(state, code)
    assert err.value.code == "token_rejected"
    assert await oauth.access_token(owner.id, "gh", MCP_URL) is None


async def _expire_soon(user_id):
    async with SessionLocal() as db:
        await db.execute(
            update(McpOAuthToken)
            .where(McpOAuthToken.user_id == user_id)
            .values(expires_at=datetime.now(UTC) + timedelta(seconds=10))
        )
        await db.commit()


async def test_refresh_near_expiry_keeps_rotated_refresh_tokens(provider, owner):
    oauth = make_oauth(provider)
    await connect(oauth, provider, owner.id)

    await _expire_soon(owner.id)
    assert await oauth.access_token(owner.id, "gh", MCP_URL) == "at-2"
    assert provider.token_requests[-1][0]["refresh_token"] == "rt-1"
    assert await oauth.access_token(owner.id, "gh", MCP_URL) == "at-2"  # fresh: no request
    assert len(provider.token_requests) == 2

    await _expire_soon(owner.id)
    assert await oauth.access_token(owner.id, "gh", MCP_URL) == "at-3"
    assert provider.token_requests[-1][0]["refresh_token"] == "rt-2"  # the rotated one

    # Asking for more validity than is left refreshes too (the tool cache does this).
    assert await oauth.access_token(owner.id, "gh", MCP_URL, min_valid=7200) == "at-4"


async def test_rejected_refresh_drops_the_token_but_keeps_the_client(provider, owner):
    oauth = make_oauth(provider)
    await connect(oauth, provider, owner.id)
    await _expire_soon(owner.id)
    provider.refresh_fails = True
    with pytest.raises(OAuthError) as err:
        await oauth.access_token(owner.id, "gh", MCP_URL)
    assert err.value.code == "token_rejected" and "revoked" in str(err.value)
    assert await oauth.access_token(owner.id, "gh", MCP_URL) is None
    assert await oauth.connected(owner.id) == {}

    await connect(oauth, provider, owner.id)  # reconnecting reuses the registration
    assert provider.registrations == 1


async def test_token_is_only_for_the_url_it_was_issued_for(provider, owner):
    oauth = make_oauth(provider)
    await connect(oauth, provider, owner.id)
    assert await oauth.access_token(owner.id, "gh", "https://1.0.0.1/mcp") is None


async def test_no_registration_endpoint_needs_a_preset_client(provider, owner):
    provider.registration = False
    oauth = make_oauth(provider)
    with pytest.raises(OAuthError) as err:
        await oauth.start(owner.id, "gh", MCP_URL)
    assert err.value.code == "no_registration"

    provider.auth_methods = None  # the default is then client_secret_basic
    preset = PresetClient("admin-app", "admin-secret", scopes=("repo",))
    url, _ = await connect(oauth, provider, owner.id, preset=preset)
    q = parse_qs(urlsplit(url).query)
    assert q["client_id"] == ["admin-app"] and q["scope"] == ["repo"]
    form, headers = provider.token_requests[-1]
    assert "client_secret" not in form
    user, secret = base64.b64decode(headers["authorization"].split()[1]).decode().split(":")
    assert (unquote(user), unquote(secret)) == ("admin-app", "admin-secret")


async def test_issuer_mismatch_is_refused(provider, owner):
    provider.issuer = "https://9.9.9.9"
    with pytest.raises(OAuthError) as err:
        await make_oauth(provider).start(owner.id, "gh", MCP_URL)
    assert err.value.code == "discovery_failed" and "issuer" in str(err.value)


async def test_user_added_servers_cannot_point_discovery_at_private_addresses(provider, owner):
    provider.auth_server = provider.issuer = "http://10.0.0.5"
    oauth = make_oauth(provider)
    with pytest.raises(OAuthError) as err:
        await oauth.start(owner.id, "mine", MCP_URL, check=True)
    assert err.value.code == "unsafe_url" and "10.0.0.5" in str(err.value)
    # An admin's catalog server is trusted with its own metadata.
    started = await oauth.start(owner.id, "gh", MCP_URL)
    assert started.authorization_url.startswith("http://10.0.0.5/authorize")


def oauth_cfg(**extra) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "models": {"default": "fake/model"},
            "mcp_servers": {
                "gh": {"transport": "streamable_http", "url": MCP_URL, "auth": "oauth"},
                "preset": {
                    "transport": "streamable_http",
                    "url": MCP_URL,
                    "auth": "oauth",
                    "oauth": {"client_id": "app", "client_secret": "s", "scopes": ["a", "b"]},
                },
            },
            **extra,
        }
    )


def test_catalog_oauth_entries_are_per_user_and_keep_oauth_out_of_the_connection():
    catalog = parse_catalog(oauth_cfg().mcp_servers)
    assert catalog["gh"].per_user and catalog["gh"].uses_oauth
    assert catalog["gh"].oauth_client is None
    assert catalog["preset"].oauth_client == PresetClient("app", "s", ("a", "b"))
    assert "oauth" not in catalog["preset"].connection
    assert "auth" not in catalog["preset"].connection
    with pytest.raises(ValueError):
        parse_catalog({"x": {"transport": "stdio", "command": "x", "auth": "oauth"}})


async def test_runs_send_the_bearer_token_once_connected(provider, owner, loads):  # noqa: F811
    cfg = oauth_cfg()
    oauth = make_oauth(provider)
    mcp = McpTools(ToolRegistry(), cfg, SessionLocal, oauth=oauth)
    assert await mcp.connections_for(owner.id, own_servers=False) == []
    assert "not connected" in mcp.last_error(owner.id, "gh")

    await connect(oauth, provider, owner.id)
    mcp.forget(owner.id, "gh")
    ((name, conn, user_added),) = await mcp.connections_for(owner.id, own_servers=False)
    assert (name, user_added, conn["headers"]) == ("gh", False, {})
    assert mcp.last_error(owner.id, "gh") is None
    assert (await call_mcp(provider, conn)).status_code == 200
    assert provider.mcp_calls[-1] == "Bearer at-1"

    # The token is fetched per request, so one refreshed meanwhile is used at once,
    # even by a connection (and its cached tools) made before.
    await _expire_soon(owner.id)
    assert (await call_mcp(provider, conn)).status_code == 200
    assert provider.mcp_calls[-1] == "Bearer at-2"
    # The cache key doesn't change with the token: tools aren't reloaded each refresh.
    ((_, again, _),) = await mcp.connections_for(owner.id, own_servers=False)
    assert mcp_mod._fingerprint(again) == mcp_mod._fingerprint(conn)


async def call_mcp(provider, conn):
    """One MCP request the way a tool call makes it: through the connection's auth."""
    transport = httpx.MockTransport(provider.handle)
    async with httpx.AsyncClient(transport=transport, auth=conn["auth"]) as client:
        return await client.post(MCP_URL, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})


async def test_a_refused_token_is_refreshed_once_and_the_request_retried(provider, owner):
    oauth = make_oauth(provider)
    mcp = McpTools(ToolRegistry(), oauth_cfg(), SessionLocal, oauth=oauth)
    await connect(oauth, provider, owner.id)
    ((_, conn, _),) = await mcp.connections_for(owner.id, own_servers=False)
    refreshes = len(provider.token_requests)

    provider.revoked.add("at-1")  # the server stops accepting it before it expires
    results = await asyncio.gather(*(call_mcp(provider, conn) for _ in range(5)))
    assert [r.status_code for r in results] == [200] * 5
    assert len(provider.token_requests) == refreshes + 1  # one refresh for all five
    assert provider.mcp_calls[-1] == "Bearer at-2"


async def test_a_refused_token_that_cannot_be_refreshed_stays_a_401(provider, owner):
    oauth = make_oauth(provider)
    mcp = McpTools(ToolRegistry(), oauth_cfg(), SessionLocal, oauth=oauth)
    await connect(oauth, provider, owner.id)
    ((_, conn, _),) = await mcp.connections_for(owner.id, own_servers=False)
    provider.revoked.add("at-1")
    provider.refresh_fails = True
    assert (await call_mcp(provider, conn)).status_code == 401
    assert await oauth.access_token(owner.id, "gh", MCP_URL) is None  # connect again


async def launch(client, provider, launch_url):
    """Open the launch link like a browser; returns the provider's (state, code)."""
    assert launch_url.startswith("http://test/oauth/start/")
    r = await client.get(launch_url)
    assert r.status_code == 303, r.text
    return provider.approve(r.headers["location"])


@pytest.fixture
async def client(provider, owner, loads):  # noqa: F811
    cfg = oauth_cfg()
    registry = ToolRegistry()
    mcp = McpTools(registry, cfg, SessionLocal, oauth=make_oauth(provider))
    app.state.harness = Harness(
        runtime=None,  # type: ignore[arg-type]
        registry=registry,
        gate=PolicyGate(cfg, SessionLocal),
        mcp=mcp,
    )
    app.dependency_overrides[current_identity] = lambda: Identity(
        user_id=owner.id, username=owner.username, is_admin=False
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    del app.state.harness


async def test_api_connects_a_catalog_server_through_the_callback(client, provider, owner):
    r = await client.get("/mcp/catalog")
    gh = next(e for e in r.json() if e["key"] == "gh")
    assert gh["oauth"] is True and gh["connected"] is False

    r = await client.post("/mcp/catalog/gh/oauth")
    assert r.status_code == 200, r.text
    state, code = await launch(client, provider, r.json()["authorization_url"])

    r = await client.get("/oauth/callback", params={"state": state, "code": code})
    assert r.status_code == 200 and "gh is connected" in r.text
    gh = next(e for e in (await client.get("/mcp/catalog")).json() if e["key"] == "gh")
    assert gh["connected"] is True

    r = await client.get("/oauth/callback", params={"state": state, "code": code})
    assert r.status_code == 400 and "expired" in r.text  # state used up

    assert (await client.delete("/mcp/catalog/gh/credentials")).status_code == 204
    async with SessionLocal() as db:
        n = await db.scalar(
            select(func.count()).select_from(McpOAuthToken).where(McpOAuthToken.user_id == owner.id)
        )
    assert n == 0


async def test_api_callback_reports_refusal_and_escapes_it(client, provider, owner):
    r = await client.post("/mcp/catalog/gh/oauth")
    state, _ = await launch(client, provider, r.json()["authorization_url"])
    r = await client.get(
        "/oauth/callback",
        params={"state": state, "error": "access_denied", "error_description": "<b>no</b>"},
    )
    assert r.status_code == 400
    assert "&lt;b&gt;no&lt;/b&gt;" in r.text and "<b>no</b>" not in r.text
    async with SessionLocal() as db:
        left = await db.scalar(
            select(func.count())
            .select_from(McpOAuthPending)
            .where(McpOAuthPending.user_id == owner.id)
        )
    assert left == 0


async def test_api_callback_can_redirect_to_the_app(client, provider):
    app.state.harness.mcp.cfg.mcp_oauth.return_url = "https://app.example/settings"
    try:
        r = await client.post("/mcp/catalog/gh/oauth")
        state, code = await launch(client, provider, r.json()["authorization_url"])
        r = await client.get("/oauth/callback", params={"state": state, "code": code})
    finally:
        app.state.harness.mcp.cfg.mcp_oauth.return_url = None
    assert r.status_code == 303
    assert r.headers["location"] == "https://app.example/settings?server=gh&status=connected"


async def test_api_errors_carry_a_code(client, provider):
    provider.registration = False
    r = await client.post("/mcp/catalog/gh/oauth")
    assert r.status_code == 422
    assert r.json()["code"] == "no_registration"
    assert (await client.post("/mcp/catalog/nope/oauth")).status_code == 404


async def test_api_own_server_with_oauth(client, provider, owner):
    r = await client.post("/mcp/servers", json={"name": "mine", "url": MCP_URL, "auth": "oauth"})
    assert r.status_code == 201, r.text
    assert r.json()["tools"] == [] and r.json()["authorization_url"]
    (server,) = (await client.get("/mcp/servers")).json()
    assert server["auth"] == "oauth" and server["oauth_connected"] is False

    state, code = await launch(client, provider, r.json()["authorization_url"])
    assert (await client.get("/oauth/callback", params={"state": state, "code": code})).is_success
    (server,) = (await client.get("/mcp/servers")).json()
    assert server["oauth_connected"] is True

    r = await client.post("/mcp/servers/mine/oauth")  # reconnect
    assert r.status_code == 200 and r.json()["authorization_url"]

    # A new URL must never get the old token.
    r = await client.patch("/mcp/servers/mine", json={"url": "https://1.0.0.1/mcp"})
    assert r.status_code == 200 and r.json()["oauth_connected"] is False

    assert (await client.delete("/mcp/servers/mine")).status_code == 204
    async with SessionLocal() as db:
        n = await db.scalar(
            select(func.count()).select_from(McpOAuthToken).where(McpOAuthToken.user_id == owner.id)
        )
    assert n == 0


# --- multi_user: the browser must be signed in as the user who asked ---------------


async def _user_with_password(password: str) -> User:
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}", password_hash=hash_password(password))
        db.add(u)
        await db.commit()
        return u


@pytest.fixture
async def multi(provider, loads):  # noqa: F811
    """An API client for `alice` with multi_user on, plus a second user `mallory`.
    Yields (client, alice, mallory)."""
    alice = await _user_with_password("alice-pw")
    mallory = await _user_with_password("mallory-pw")
    cfg = oauth_cfg(switches={"multi_user": True})
    registry = ToolRegistry()
    app.state.harness = Harness(
        runtime=None,  # type: ignore[arg-type]
        registry=registry,
        gate=PolicyGate(cfg, SessionLocal),
        mcp=McpTools(registry, cfg, SessionLocal, oauth=make_oauth(provider)),
    )
    app.dependency_overrides[current_identity] = lambda: Identity(
        user_id=alice.id, username=alice.username, is_admin=False
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c, alice, mallory
    app.dependency_overrides.clear()
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(User).where(User.id.in_([alice.id, mallory.id])))
        names = [alice.username.lower(), mallory.username.lower()]
        await db.execute(delete(LoginFailure).where(LoginFailure.username.in_(names)))
        await db.commit()


def _browser():
    """A separate browser: its own cookie jar."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def _sign_in(browser, launch_url, username, password, csrf=None):
    r = await browser.get(launch_url)
    assert r.status_code == 200 and "Sign in" in r.text
    token = csrf if csrf is not None else re.search(r'name="csrf" value="([^"]+)"', r.text)[1]
    return await browser.post(
        launch_url, data={"csrf": token, "username": username, "password": password}
    )


async def test_launch_needs_the_starting_user_signed_in_in_that_browser(multi, provider):
    client, alice, _ = multi
    launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]

    async with _browser() as browser:
        r = await _sign_in(browser, launch_url, alice.username, "alice-pw")
        assert r.status_code == 303 and r.headers["location"].startswith(f"{ISSUER}/authorize")
        cookie = r.headers["set-cookie"].lower()
        assert "harness_browser=" in cookie and "path=/oauth" in cookie
        assert "httponly" in cookie and "samesite=lax" in cookie

        # Signed in now: the link goes straight on, and the callback completes.
        r = await browser.get(launch_url)
        assert r.status_code == 303
        state, code = provider.approve(r.headers["location"])
        r = await browser.get("/oauth/callback", params={"state": state, "code": code})
        assert r.status_code == 200 and "gh is connected" in r.text

        token = browser.cookies["harness_browser"]
    async with SessionLocal() as db:
        # The browser cookie is no API token.
        assert await token_user(db, token, API_SCOPE) is None
        assert (await token_user(db, token, BROWSER_SCOPE)).id == alice.id


async def test_someone_else_cannot_approve_your_link(multi, provider):
    client, _, mallory = multi
    launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]
    async with _browser() as victim:
        r = await _sign_in(victim, launch_url, mallory.username, "mallory-pw")
        assert r.status_code == 403 and "another account" in r.text
        assert "harness_browser" not in victim.cookies

        r = await _sign_in(victim, launch_url, mallory.username, "wrong")
        assert r.status_code == 401 and "Wrong username or password" in r.text


async def test_callback_in_another_browser_is_refused_and_uses_up_the_flow(multi, provider):
    client, alice, _ = multi
    launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]
    async with _browser() as browser:
        r = await _sign_in(browser, launch_url, alice.username, "alice-pw")
        state, code = provider.approve(r.headers["location"])
    async with _browser() as other:
        r = await other.get("/oauth/callback", params={"state": state, "code": code})
        assert r.status_code == 400 and "signed in as the account that asked" in r.text
    assert provider.token_requests == []  # the code was never exchanged
    async with _browser() as browser:  # and the state is gone, even for the right browser
        r = await browser.get("/oauth/callback", params={"state": state, "code": code})
        assert "expired" in r.text
    assert (await client.get("/mcp/catalog")).json()[0]["connected"] is False


async def test_sign_in_form_needs_its_csrf_cookie(multi):
    client, alice, _ = multi
    launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]
    async with _browser() as browser:
        r = await _sign_in(browser, launch_url, alice.username, "alice-pw", csrf="forged")
        assert r.status_code == 400 and "expired" in r.text
    async with _browser() as hostile:  # a cross-site post carries no CSRF cookie
        r = await hostile.post(
            launch_url, data={"csrf": "x", "username": alice.username, "password": "alice-pw"}
        )
        assert r.status_code == 400 and "harness_browser" not in hostile.cookies


async def test_a_browser_signed_in_as_someone_else_is_asked_again(multi, provider):
    client, alice, mallory = multi
    async with _browser() as browser:
        async with SessionLocal() as db:
            token = await issue_token(db, mallory.id, BROWSER_SCOPE)
        browser.cookies.set("harness_browser", token, path="/oauth")
        launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]
        r = await browser.get(launch_url)
        assert r.status_code == 200 and "signed in as a different account" in r.text


async def test_unknown_launch_link_says_so(multi):
    async with _browser() as browser:
        r = await browser.get(f"/oauth/start/{uuid.uuid4()}")
        assert r.status_code == 400 and "expired" in r.text


async def test_sign_in_form_is_rate_limited(multi):
    client, alice, _ = multi
    app.state.harness.mcp.cfg.login_limits.per_user_ip = 2
    try:
        launch_url = (await client.post("/mcp/catalog/gh/oauth")).json()["authorization_url"]
        async with _browser() as browser:
            for _ in range(2):
                r = await _sign_in(browser, launch_url, alice.username, "wrong")
                assert r.status_code == 401
            r = await _sign_in(browser, launch_url, alice.username, "alice-pw")
            assert r.status_code == 429 and "Too many failed sign-ins" in r.text
            assert int(r.headers["retry-after"]) > 0
            assert "harness_browser" not in browser.cookies
    finally:
        app.state.harness.mcp.cfg.login_limits.per_user_ip = 5
