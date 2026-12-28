"""Sign in with Google (OpenID Connect), for multi_user mode.

GET /auth/google/start redirects to Google with PKCE, a one-time `state` and a
`nonce`, kept encrypted in `google_login_flows` until the callback. The callback
exchanges the code (with the client secret: this is a confidential client) and
verifies the ID token against Google's published keys: signature (RS256), issuer,
audience (our client id), expiry and the nonce, and that the email is verified.

Then it finds the user: by `google_sub` (Google's stable id), else by a matching
`email` an admin gave the account, which links it. A first sign-in creates the
account only for a Google Workspace domain in `allowed_domains` (the token's `hd`
claim, which Google sets for Workspace accounts only) or an address in
`allowed_emails`. Everyone else is refused.

The browser gets a cookie for the OAuth pages (BROWSER_SCOPE), and the web app gets
a one-time code in the URL fragment, exchanged once with POST /auth/google/exchange
for an API token. The API token itself never appears in a URL.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import GoogleLoginConfig
from harness.security import decrypt, encrypt, hash_token
from harness.storage import GoogleLoginFlow, User

log = logging.getLogger(__name__)

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
ISSUERS = ("https://accounts.google.com", "accounts.google.com")
FLOW_TTL = timedelta(minutes=10)
KEYS_TTL = 3600.0  # Google rotates its keys slowly; an unknown kid refetches anyway
HTTP_TIMEOUT = 15.0


class GoogleLoginError(Exception):
    """`code` is stable; the message is for people."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Flow:
    verifier: str
    nonce: str
    next: str  # where to go after: "" for the web app, or an /oauth/start/... path


def safe_next(value: str | None) -> str:
    """Only the web app ("") or an OAuth launch link on this server: never an open
    redirect to another site."""
    if value and value.startswith("/oauth/start/") and "//" not in value and "\\" not in value:
        return value
    return ""


class GoogleLogin:
    def __init__(
        self,
        cfg: GoogleLoginConfig,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        http: Callable[[], httpx.AsyncClient] | None = None,
    ):
        self.cfg = cfg
        self.sessionmaker = sessionmaker
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self._http = http or (lambda: httpx.AsyncClient(timeout=HTTP_TIMEOUT))
        self._keys: dict[str, Any] = {}
        self._keys_at = 0.0

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled and bool(self.client_id and self.client_secret)

    async def start(self, next_path: str | None = None) -> str:
        """The Google URL to send the browser to."""
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        flow = Flow(verifier=verifier, nonce=nonce, next=safe_next(next_path))
        async with self.sessionmaker() as db:
            await db.execute(
                delete(GoogleLoginFlow).where(GoogleLoginFlow.expires_at < datetime.now(UTC))
            )
            db.add(
                GoogleLoginFlow(
                    state_hash=hash_token(state),
                    flow_ciphertext=encrypt(json.dumps(asdict(flow))),
                    expires_at=datetime.now(UTC) + FLOW_TTL,
                )
            )
            await db.commit()
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge.decode().rstrip("="),
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
        return f"{AUTH_URL}?{urlencode(params)}"

    async def take_flow(self, state: str) -> Flow:
        """Remove and return the flow for this state (once only)."""
        async with self.sessionmaker() as db:
            row = await db.scalar(
                delete(GoogleLoginFlow)
                .where(GoogleLoginFlow.state_hash == hash_token(state))
                .returning(GoogleLoginFlow)
            )
            await db.commit()
        if row is None or row.expires_at <= datetime.now(UTC):
            raise GoogleLoginError("invalid_state", "this sign-in link expired; start again")
        return Flow(**json.loads(decrypt(row.flow_ciphertext)))

    async def finish(self, flow: Flow, code: str) -> User:
        """The signed-in user, for a flow from take_flow."""
        async with self._http() as http:
            try:
                response = await http.post(
                    TOKEN_URL,
                    data={
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": self.redirect_uri,
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                        "code_verifier": flow.verifier,
                    },
                )
            except httpx.HTTPError as exc:
                raise GoogleLoginError("google_unavailable", "cannot reach Google") from exc
            if response.status_code != 200:
                raise GoogleLoginError("google_refused", "Google refused the sign-in")
            id_token = response.json().get("id_token")
            if not id_token:
                raise GoogleLoginError("google_refused", "Google sent no ID token")
            claims = await self.verify(http, id_token, flow.nonce)
        return await self.user_for(claims)

    async def verify(self, http: httpx.AsyncClient, id_token: str, nonce: str) -> dict[str, Any]:
        try:
            kid = jwt.get_unverified_header(id_token).get("kid")
            key = await self._key(http, kid)
            claims = jwt.decode(
                id_token,
                key,
                algorithms=["RS256"],
                audience=self.client_id,
                issuer=ISSUERS,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
                leeway=30,
            )
        except jwt.PyJWTError as exc:
            raise GoogleLoginError("invalid_token", f"the ID token is invalid: {exc}") from exc
        if not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
            raise GoogleLoginError("invalid_token", "the ID token was not issued for this sign-in")
        if not claims.get("email") or claims.get("email_verified") is not True:
            raise GoogleLoginError("email_unverified", "your Google email is not verified")
        return claims

    async def _key(self, http: httpx.AsyncClient, kid: str | None) -> Any:
        if kid not in self._keys or time.monotonic() - self._keys_at > KEYS_TTL:
            try:
                response = await http.get(JWKS_URL)
                response.raise_for_status()
                keys = response.json()["keys"]
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                raise GoogleLoginError("google_unavailable", "cannot fetch Google's keys") from exc
            self._keys = {k["kid"]: jwt.PyJWK(k).key for k in keys if k.get("kid")}
            self._keys_at = time.monotonic()
        if kid not in self._keys:
            raise GoogleLoginError("invalid_token", "the ID token is signed with an unknown key")
        return self._keys[kid]

    def may_join(self, claims: dict[str, Any]) -> bool:
        """May this Google account create its own account here?"""
        email = str(claims["email"]).lower()
        domains = {d.lower() for d in self.cfg.allowed_domains}
        emails = {e.lower() for e in self.cfg.allowed_emails}
        return email in emails or (bool(claims.get("hd")) and claims["hd"].lower() in domains)

    async def user_for(self, claims: dict[str, Any]) -> User:
        sub, email = str(claims["sub"]), str(claims["email"]).lower()
        async with self.sessionmaker() as db:
            user = await db.scalar(select(User).where(User.google_sub == sub))
            if user is None:
                user = await db.scalar(select(User).where(func.lower(User.email) == email))
                if user is not None:
                    if user.google_sub and user.google_sub != sub:
                        raise GoogleLoginError(
                            "not_allowed", "this account is linked to another Google account"
                        )
                    user.google_sub = sub
                elif self.may_join(claims):
                    taken = await db.scalar(select(User.id).where(User.username == email[:120]))
                    username = f"{email[:100]}-{sub[-8:]}" if taken else email[:120]
                    user = User(username=username, email=email, google_sub=sub)
                    db.add(user)
                    log.info("created user %s from Google sign-in", username)
                else:
                    raise GoogleLoginError(
                        "not_allowed",
                        f"{email} has no account here; ask an admin to add one with this email",
                    )
                await db.commit()
                await db.refresh(user)
            return user
