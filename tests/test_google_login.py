"""Sign in with Google: ID token checks, who may join, the redirect and the code exchange.

Google is faked with httpx.MockTransport: a token endpoint that checks the PKCE
verifier and returns an ID token signed with a test RSA key, and a JWKS endpoint.
"""

import base64
import hashlib
import time
import uuid
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import delete, select

from harness.api import google_auth
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import HarnessConfig
from harness.db import SessionLocal
from harness.google_login import (
    AUTH_URL,
    JWKS_URL,
    TOKEN_URL,
    GoogleLogin,
    GoogleLoginError,
    safe_next,
)
from harness.identity import API_SCOPE, BROWSER_SCOPE, LOGIN_CODE_SCOPE, token_user
from harness.policy import PolicyGate
from harness.storage import GoogleLoginFlow, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools

CLIENT_ID = "harness-test.apps.googleusercontent.com"
REDIRECT = "http://test/auth/google/callback"


class FakeGoogle:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = "k1"
        self.codes: dict[str, dict] = {}  # code -> {challenge, nonce, claims}
        self.claims: dict = {}  # overrides for the next ID token
        self.token_requests: list[dict] = []

    def approve(self, url: str, **claims) -> tuple[str, str]:
        """The user picks an account; returns (state, code) for the callback."""
        assert url.startswith(AUTH_URL)
        q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        assert q["client_id"] == CLIENT_ID and q["redirect_uri"] == REDIRECT
        assert q["code_challenge_method"] == "S256" and "openid" in q["scope"].split()
        code = uuid.uuid4().hex
        self.codes[code] = {"challenge": q["code_challenge"], "nonce": q["nonce"], **claims}
        return q["state"], code

    def id_token(self, **claims) -> str:
        now = int(time.time())
        body = {
            "iss": "https://accounts.google.com",
            "aud": CLIENT_ID,
            "sub": uuid.uuid4().hex,
            "email": "ann@example.com",
            "email_verified": True,
            "iat": now,
            "exp": now + 3600,
            **claims,
        }
        return jwt.encode(body, self.key, algorithm="RS256", headers={"kid": self.kid})

    def handler(self, request: httpx.Request) -> httpx.Response:
        if str(request.url) == JWKS_URL:
            jwk = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
            return httpx.Response(200, json={"keys": [{**jwk, "kid": self.kid, "alg": "RS256"}]})
        assert str(request.url) == TOKEN_URL and request.method == "POST"
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.token_requests.append(form)
        grant = self.codes.pop(form.get("code", ""), None)
        if grant is None or form.get("client_secret") != "secret":
            return httpx.Response(400, json={"error": "invalid_grant"})
        digest = hashlib.sha256(form["code_verifier"].encode()).digest()
        if base64.urlsafe_b64encode(digest).decode().rstrip("=") != grant.pop("challenge"):
            return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(200, json={"id_token": self.id_token(**grant)})

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


def cfg(multi_user=True, **google) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "models": {"default": "fake/model"},
            "switches": {"multi_user": multi_user},
            "google_login": {"enabled": True, "allowed_domains": ["example.com"], **google},
        }
    )


def make_login(google: FakeGoogle, config: HarnessConfig) -> GoogleLogin:
    return GoogleLogin(
        config.google_login,
        SessionLocal,
        client_id=CLIENT_ID,
        client_secret="secret",
        redirect_uri=REDIRECT,
        http=google.http,
    )


@pytest.fixture
def google():
    return FakeGoogle()


@pytest.fixture
async def cleanup():
    """Emails (and subs) used by a test; their users are deleted afterwards."""
    tag = uuid.uuid4().hex[:8]
    yield tag
    async with SessionLocal() as db:
        await db.execute(delete(User).where(User.email.like(f"%{tag}%")))
        await db.execute(delete(User).where(User.google_sub.like(f"{tag}%")))
        await db.execute(delete(GoogleLoginFlow))
        await db.commit()


def _client(google: FakeGoogle, config: HarnessConfig):
    registry = ToolRegistry()
    app.state.harness = Harness(
        runtime=None,  # type: ignore[arg-type]
        registry=registry,
        gate=PolicyGate(config, SessionLocal),
        mcp=McpTools(registry, config, SessionLocal),
        google=make_login(google, config),
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
async def browser(google):
    async with _client(google, cfg()) as c:
        yield c
    del app.state.harness


def _fragment(location: str) -> dict[str, str]:
    assert location.startswith(google_auth.frontend_url() + "#")
    return {k: v[0] for k, v in parse_qs(location.split("#", 1)[1]).items()}


async def _sign_in(browser, google, next_path="", **claims):
    r = await browser.get("/auth/google/start", params={"next": next_path})
    assert r.status_code == 303
    state, code = google.approve(r.headers["location"], **claims)
    return await browser.get("/auth/google/callback", params={"state": state, "code": code})


# --- the whole flow -----------------------------------------------------------------


async def test_sign_in_creates_a_workspace_user_and_hands_the_app_a_one_time_code(
    browser, google, cleanup
):
    email = f"ann-{cleanup}@example.com"
    r = await _sign_in(browser, google, email=email, hd="example.com", sub=f"{cleanup}-1")
    assert r.status_code == 303
    code = _fragment(r.headers["location"])["login_code"]
    assert "harness_browser=" in r.headers["set-cookie"]  # for the OAuth pages too
    assert google.token_requests[0]["code_verifier"]  # PKCE

    r = await browser.post("/auth/google/exchange", json={"code": code})
    assert r.status_code == 200
    token = r.json()["access_token"]
    async with SessionLocal() as db:
        user = await token_user(db, token, API_SCOPE)
        assert user.email == email and user.google_sub == f"{cleanup}-1"
        assert user.username == email and user.password_hash is None
        assert await token_user(db, code, LOGIN_CODE_SCOPE) is None
        assert (await token_user(db, browser.cookies["harness_browser"], BROWSER_SCOPE)).id == (
            user.id
        )

    # The code works once, and the API token isn't a login code or the other way round.
    assert (await browser.post("/auth/google/exchange", json={"code": code})).status_code == 401
    r = await browser.post("/auth/google/exchange", json={"code": token})
    assert r.status_code == 401

    # Signing in again finds the same user by sub, even with a new email.
    r = await _sign_in(
        browser, google, email=f"ann2-{cleanup}@example.com", hd="example.com", sub=f"{cleanup}-1"
    )
    code = _fragment(r.headers["location"])["login_code"]
    token = (await browser.post("/auth/google/exchange", json={"code": code})).json()
    async with SessionLocal() as db:
        assert (await token_user(db, token["access_token"], API_SCOPE)).id == user.id


async def test_a_state_works_once(browser, google, cleanup):
    r = await browser.get("/auth/google/start")
    state, code = google.approve(
        r.headers["location"], email=f"a-{cleanup}@example.com", hd="example.com"
    )
    r = await browser.get("/auth/google/callback", params={"state": state, "code": code})
    assert "login_code" in _fragment(r.headers["location"])
    r = await browser.get("/auth/google/callback", params={"state": state, "code": code})
    assert _fragment(r.headers["location"])["login_error"] == "invalid_state"
    assert "harness_browser" not in r.headers.get("set-cookie", "")


async def test_strangers_are_refused_and_nothing_is_created(browser, google, cleanup):
    email = f"bob-{cleanup}@gmail.com"
    r = await _sign_in(browser, google, email=email, sub=f"{cleanup}-2")
    fragment = _fragment(r.headers["location"])
    assert fragment["login_error"] == "not_allowed" and "ask an admin" in fragment["message"]
    async with SessionLocal() as db:
        assert await db.scalar(select(User).where(User.email == email)) is None


async def test_cancelling_at_google_says_so(browser, google):
    r = await browser.get("/auth/google/start")
    state, _ = google.approve(r.headers["location"])
    r = await browser.get(
        "/auth/google/callback", params={"state": state, "error": "access_denied"}
    )
    assert _fragment(r.headers["location"])["login_error"] == "access_denied"
    assert google.token_requests == []


async def test_an_admin_given_email_links_an_existing_account(browser, google, cleanup):
    email = f"carol-{cleanup}@other.org"  # not an allowed domain: linking needs no join
    async with SessionLocal() as db:
        carol = User(username=f"carol-{cleanup}", email=email)
        db.add(carol)
        await db.commit()

    r = await _sign_in(browser, google, email=email.upper(), sub=f"{cleanup}-3")
    code = _fragment(r.headers["location"])["login_code"]
    token = (await browser.post("/auth/google/exchange", json={"code": code})).json()
    async with SessionLocal() as db:
        user = await token_user(db, token["access_token"], API_SCOPE)
        assert user.id == carol.id and user.google_sub == f"{cleanup}-3"

    # Another Google account with the same address can't take it over.
    r = await _sign_in(browser, google, email=email, sub=f"{cleanup}-4")
    assert _fragment(r.headers["location"])["login_error"] == "not_allowed"


async def test_next_goes_back_to_the_oauth_launch_link_without_a_login_code(
    browser, google, cleanup
):
    launch = f"/oauth/start/{uuid.uuid4()}"
    r = await _sign_in(
        browser, google, next_path=launch, email=f"d-{cleanup}@example.com", hd="example.com"
    )
    assert r.status_code == 303 and r.headers["location"] == launch
    assert "harness_browser=" in r.headers["set-cookie"]
    async with SessionLocal() as db:
        assert await db.scalar(select(User).where(User.email == f"d-{cleanup}@example.com"))

    # A failure there is a page, since the web app isn't involved.
    r = await _sign_in(browser, google, next_path=launch, email=f"e-{cleanup}@gmail.com")
    assert r.status_code == 400 and "no account here" in r.text


def test_next_cannot_leave_the_server():
    assert safe_next("/oauth/start/abc") == "/oauth/start/abc"
    for bad in ["https://evil.example", "//evil.example", "/oauth/start//evil", "/admin", None]:
        assert safe_next(bad) == ""
    assert safe_next("/oauth/start/\\evil") == ""


async def test_providers_and_start_follow_the_switches(google):
    async with _client(google, cfg()) as c:
        assert (await c.get("/auth/providers")).json() == {
            "multi_user": True,
            "password": True,
            "google": True,
        }
    async with _client(google, cfg(multi_user=False)) as c:
        assert (await c.get("/auth/providers")).json()["google"] is False
        assert (await c.get("/auth/google/start")).status_code == 404
    async with _client(google, cfg(enabled=False)) as c:
        assert (await c.get("/auth/providers")).json()["google"] is False
    del app.state.harness


# --- the ID token -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claims", "code"),
    [
        ({"aud": "someone-else"}, "invalid_token"),
        ({"iss": "https://evil.example"}, "invalid_token"),
        ({"exp": int(time.time()) - 120}, "invalid_token"),
        ({"nonce": "other"}, "invalid_token"),
        ({"email_verified": False}, "email_unverified"),
        ({"email_verified": "true"}, "email_unverified"),  # must be the boolean
    ],
)
async def test_bad_id_tokens_are_refused(google, claims, code):
    login = make_login(google, cfg())
    token = google.id_token(**{"nonce": "n1", **claims})
    async with google.http() as http:
        with pytest.raises(GoogleLoginError) as err:
            await login.verify(http, token, "n1")
    assert err.value.code == code


async def test_a_token_signed_by_another_key_is_refused(google):
    login = make_login(google, cfg())
    forged = FakeGoogle()  # same kid, different key
    async with google.http() as http:
        with pytest.raises(GoogleLoginError) as err:
            await login.verify(http, forged.id_token(nonce="n1"), "n1")
    assert err.value.code == "invalid_token"


def test_only_workspace_accounts_join_by_domain(google):
    login = make_login(google, cfg(allowed_emails=["Guest@Gmail.com"]))
    assert login.may_join({"email": "ann@example.com", "hd": "example.com"})
    # The email says example.com, but without `hd` Google doesn't vouch for the domain.
    assert not login.may_join({"email": "ann@example.com"})
    assert not login.may_join({"email": "ann@other.org", "hd": "other.org"})
    assert login.may_join({"email": "guest@gmail.com"})


async def test_the_oauth_sign_in_page_offers_google(google):
    """The launch link's sign-in form links to Google, coming back to the link."""
    from harness.api.oauth_pages import _sign_in as sign_in_page

    async with _client(google, cfg()):
        h = app.state.harness
        pending_id = uuid.uuid4()
        page = sign_in_page(h, pending_id, "gh", None).body.decode()
        assert f"/auth/google/start?next=%2Foauth%2Fstart%2F{pending_id}" in page
        h.google = None
        assert "Google" not in sign_in_page(h, pending_id, "gh", None).body.decode()
    del app.state.harness


async def test_logout_revokes_the_token(browser, google, cleanup):
    r = await _sign_in(browser, google, email=f"f-{cleanup}@example.com", hd="example.com")
    code = _fragment(r.headers["location"])["login_code"]
    token = (await browser.post("/auth/google/exchange", json={"code": code})).json()[
        "access_token"
    ]
    r = await browser.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 204
    async with SessionLocal() as db:
        assert await token_user(db, token, API_SCOPE) is None
    assert (await browser.post("/auth/logout")).status_code == 204
