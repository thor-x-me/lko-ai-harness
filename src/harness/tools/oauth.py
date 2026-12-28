"""OAuth for MCP servers, following the MCP authorization spec.

Two steps, because the user approves in a browser:

1. `start` (POST /mcp/catalog/{key}/oauth or /mcp/servers/{name}/oauth). Discovery:
   an unauthenticated request to the server for its `WWW-Authenticate` header, the
   protected resource metadata (RFC 9728), then the authorization server's metadata
   (RFC 8414, issuer checked). The client is the one configured for a catalog entry,
   else the user's earlier registration with that issuer, else a new one by dynamic
   client registration (RFC 7591). Returns the authorization URL, with PKCE (S256), a
   one-time `state` and the resource indicator (RFC 8707). The flow is kept in
   `mcp_oauth_pending` under the state's SHA-256 until it expires.
2. `finish` (GET /oauth/callback). Takes the pending row by its state (once only),
   exchanges the code with the PKCE verifier, and stores the tokens encrypted in
   `mcp_oauth_tokens`.

`access_token` gives a run its bearer token, refreshing it first when it is close to
expiry and keeping a rotated refresh token. A token is only ever sent to the server
URL it was issued for: if the server's URL changes, the user connects again.

For servers users add themselves (`check=True`) every URL this module fetches is
checked with `check_url` first, since the server, not the admin, chose them.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote, urlencode, urlsplit
from uuid import UUID

import httpx
from mcp.client.auth.oauth2 import PKCEParameters
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
    get_client_metadata_scopes,
    handle_auth_metadata_response,
    handle_protected_resource_response,
    issuers_match,
)
from mcp.shared.auth import OAuthClientMetadata, OAuthMetadata, OAuthToken
from mcp.shared.auth_utils import check_resource_allowed, resource_url_from_server_url
from pydantic import AnyUrl, ValidationError
from sqlalchemy import delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import McpOAuthConfig
from harness.security import decrypt, encrypt, hash_token
from harness.storage import McpOAuthPending, McpOAuthToken
from harness.tools.netguard import public_only_transport

log = logging.getLogger(__name__)

HTTP_TIMEOUT = 15.0
# Refresh a token this long before it expires, so one that a run picked up stays valid
# for the run (the caller can ask for more, e.g. to cover its tool cache).
REFRESH_MARGIN = 60.0
# How long a worker may hold the right to refresh a token: longer than a token request
# can take, so a live claim is never stolen; a crashed worker's claim lapses after it.
CLAIM_SECONDS = HTTP_TIMEOUT + 15
CLAIM_POLL = 0.25
_GONE = "this authorization link is unknown, used or expired; start again"
MCP_PROTOCOL_VERSION = "2025-06-18"


class OAuthError(Exception):
    """A step of the flow failed. `code` is short and stable; the message is for people."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PresetClient:
    """A client the admin registered with the provider (catalog `oauth:`)."""

    client_id: str
    client_secret: str | None = None
    scopes: tuple[str, ...] = ()


@dataclass
class _Client:
    client_id: str
    client_secret: str | None
    auth_method: str  # client_secret_basic | client_secret_post | none
    secret_expires_at: int | None = None  # unix seconds; None or 0 = never

    def expired(self) -> bool:
        exp = self.secret_expires_at
        return bool(exp) and exp <= datetime.now(UTC).timestamp() + 60  # type: ignore[operator]


@dataclass
class _Flow:
    """What `start` found, kept encrypted in the pending row until the callback."""

    server_url: str
    issuer: str
    token_endpoint: str
    resource: str | None
    scope: str | None
    client: dict[str, Any]
    verifier: str
    check: bool
    authorization_url: str = ""  # the provider's, with state and PKCE challenge


@dataclass(frozen=True)
class Connected:
    user_id: UUID
    server: str


@dataclass(frozen=True)
class Started:
    """launch_url: the harness link the user opens (GET /oauth/start/{id}); it checks
    the browser, then sends it on to authorization_url, the provider's consent page."""

    pending_id: UUID
    launch_url: str
    authorization_url: str


def _now() -> datetime:
    return datetime.now(UTC)


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _pick_auth_method(supported: list[str] | None, has_secret: bool) -> str:
    if not has_secret:
        return "none"
    if supported is None:  # RFC 8414: the default is client_secret_basic
        return "client_secret_basic"
    for method in ("client_secret_basic", "client_secret_post"):
        if method in supported:
            return method
    return "client_secret_post"


def _error_text(response: httpx.Response) -> str:
    """The provider's OAuth error, if it sent one, else the status line."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("error"):
        detail = body.get("error_description")
        return f"{body['error']}: {detail}"[:300] if detail else str(body["error"])[:300]
    return f"HTTP {response.status_code}"


class McpOAuth:
    def __init__(
        self,
        cfg: McpOAuthConfig,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        base_url: str,
        check_url: Callable[[str], Any],
        http: Callable[[], httpx.AsyncClient] | None = None,
        allow_private: bool = False,
    ):
        """base_url: where browsers reach this server (Settings.public_base_url).
        check_url: async callable that raises ValueError for a URL a user-added server
        may not make us fetch (tools.mcp.check_url with the configured policy).
        http: builds the HTTP client; tests pass one with a mock transport."""
        self.cfg = cfg
        self.sessionmaker = sessionmaker
        self.base_url = base_url.rstrip("/")
        self.redirect_uri = f"{self.base_url}/oauth/callback"
        self._check_url = check_url
        self._http_factory = http
        self.allow_private = allow_private
        self._locks: dict[tuple[UUID, str], asyncio.Lock] = {}

    def _http(self, check: bool = False) -> httpx.AsyncClient:
        """For a user-added server (check=True), connections can only reach public
        addresses, checked as each is made (netguard), not just when a URL is seen."""
        if self._http_factory is not None:
            return self._http_factory()
        guarded = check and not self.allow_private
        return httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            transport=public_only_transport() if guarded else None,
            trust_env=not guarded,
        )

    # --- step 1 -----------------------------------------------------------------

    async def start(
        self,
        user_id: UUID,
        server: str,
        server_url: str,
        *,
        preset: PresetClient | None = None,
        check: bool = False,
    ) -> Started:
        """Discover, register if needed, and keep the flow pending until the callback."""
        async with self._http(check) as http:
            www_url, www_scope = await self._challenge(http, server_url, check)
            prm = await self._resource_metadata(http, www_url, server_url, check)
            resource = resource_url_from_server_url(server_url)
            auth_server = None
            if prm is not None:
                if not check_resource_allowed(resource, str(prm.resource)):
                    raise OAuthError(
                        "discovery_failed",
                        f"the server's metadata names another resource ({prm.resource})",
                    )
                resource = str(prm.resource)
                if prm.authorization_servers:
                    auth_server = str(prm.authorization_servers[0])
            asm = await self._server_metadata(http, auth_server, server_url, check)
            if asm.code_challenge_methods_supported is not None and (
                "S256" not in asm.code_challenge_methods_supported
            ):
                raise OAuthError(
                    "discovery_failed", "the authorization server does not support PKCE S256"
                )
            authorize = str(asm.authorization_endpoint)
            if urlsplit(authorize).scheme not in ("https", "http"):
                raise OAuthError("unsafe_url", "the authorization endpoint is not an http(s) URL")

            if preset is not None:
                scope = " ".join(preset.scopes) or None
            else:
                scope = get_client_metadata_scopes(www_scope, prm)
            issuer = str(asm.issuer)
            client = await self._client(http, user_id, server, asm, issuer, scope, preset, check)

        pkce = PKCEParameters.generate()
        state = secrets.token_urlsafe(32)
        params = {
            "response_type": "code",
            "client_id": client.client_id,
            "redirect_uri": self.redirect_uri,
            "state": state,
            "code_challenge": pkce.code_challenge,
            "code_challenge_method": "S256",
        }
        if resource:
            params["resource"] = resource
        if scope:
            params["scope"] = scope
        authorization_url = (
            f"{authorize}{'&' if urlsplit(authorize).query else '?'}{urlencode(params)}"
        )
        flow = _Flow(
            server_url=server_url,
            issuer=issuer,
            token_endpoint=str(asm.token_endpoint),
            resource=resource,
            scope=scope,
            client=asdict(client),
            verifier=pkce.code_verifier,
            check=check,
            authorization_url=authorization_url,
        )
        row = McpOAuthPending(
            state_hash=hash_token(state),
            user_id=user_id,
            server=server,
            flow_ciphertext=encrypt(json.dumps(asdict(flow))),
            expires_at=_now() + timedelta(seconds=self.cfg.state_ttl_seconds),
        )
        async with self.sessionmaker() as db:
            await db.execute(delete(McpOAuthPending).where(McpOAuthPending.expires_at < _now()))
            db.add(row)
            await db.commit()
            pending_id = row.id
        return Started(
            pending_id=pending_id,
            launch_url=f"{self.base_url}/oauth/start/{pending_id}",
            authorization_url=authorization_url,
        )

    async def _get(self, http: httpx.AsyncClient, url: str, check: bool) -> httpx.Response:
        await self._safe(url, check)
        return await http.send(
            httpx.Request("GET", url, headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION})
        )

    async def _safe(self, url: str, check: bool) -> None:
        if check:
            try:
                await self._check_url(url)
            except ValueError as exc:
                raise OAuthError("unsafe_url", str(exc)) from exc

    async def _challenge(
        self, http: httpx.AsyncClient, server_url: str, check: bool
    ) -> tuple[str | None, str | None]:
        """Ask the server without a token; a 401 says where its metadata is and what
        scope it wants. Any other answer leaves discovery to the well-known URLs."""
        await self._safe(server_url, check)
        body = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.cfg.client_name, "version": "1"},
            },
        }
        try:
            response = await http.post(
                server_url,
                json=body,
                headers={"Accept": "application/json, text/event-stream"},
            )
        except httpx.HTTPError as exc:
            raise OAuthError("discovery_failed", f"cannot reach {server_url}: {exc}") from exc
        if response.status_code != 401:
            return None, None
        url = extract_resource_metadata_from_www_auth(response)
        if url:
            await self._safe(url, check)
        return url, extract_scope_from_www_auth(response)

    async def _resource_metadata(self, http, www_url, server_url, check):
        for url in build_protected_resource_metadata_discovery_urls(www_url, server_url):
            try:
                found = await handle_protected_resource_response(await self._get(http, url, check))
            except httpx.HTTPError:
                continue
            if found is not None:
                return found
        return None

    async def _server_metadata(
        self, http: httpx.AsyncClient, auth_server: str | None, server_url: str, check: bool
    ) -> OAuthMetadata:
        expected = auth_server or _origin(server_url)
        for url in build_oauth_authorization_server_metadata_discovery_urls(
            auth_server, server_url
        ):
            try:
                keep_going, asm = await handle_auth_metadata_response(
                    await self._get(http, url, check)
                )
            except httpx.HTTPError:
                continue
            if asm is not None:
                if not issuers_match(str(asm.issuer), expected):
                    raise OAuthError(
                        "discovery_failed",
                        f"authorization server metadata names issuer {asm.issuer}, "
                        f"expected {expected}",
                    )
                return asm
            if not keep_going:
                break
        if auth_server is None:
            # Servers from before protected resource metadata (MCP 2025-03-26): the
            # endpoints sit at fixed paths on the server's own origin.
            base = _origin(server_url)
            return OAuthMetadata(
                issuer=AnyUrl(base),
                authorization_endpoint=AnyUrl(f"{base}/authorize"),
                token_endpoint=AnyUrl(f"{base}/token"),
                registration_endpoint=AnyUrl(f"{base}/register"),
            )
        raise OAuthError(
            "discovery_failed", f"no authorization server metadata found for {auth_server}"
        )

    async def _client(
        self,
        http: httpx.AsyncClient,
        user_id: UUID,
        server: str,
        asm: OAuthMetadata,
        issuer: str,
        scope: str | None,
        preset: PresetClient | None,
        check: bool,
    ) -> _Client:
        supported = asm.token_endpoint_auth_methods_supported
        if preset is not None:
            method = _pick_auth_method(supported, preset.client_secret is not None)
            return _Client(preset.client_id, preset.client_secret, method)

        async with self.sessionmaker() as db:
            row = await db.scalar(
                select(McpOAuthToken).where(
                    McpOAuthToken.user_id == user_id, McpOAuthToken.server == server
                )
            )
        if row is not None and issuers_match(row.issuer, issuer):
            known = _Client(**json.loads(decrypt(row.client_ciphertext)))
            if not known.expired():
                return known

        if asm.registration_endpoint is None:
            raise OAuthError(
                "no_registration",
                "the authorization server does not support dynamic client registration; "
                "an admin must register a client and set oauth.client_id for this server",
            )
        method = _pick_auth_method(supported, has_secret=True)
        metadata = OAuthClientMetadata(
            redirect_uris=[AnyUrl(self.redirect_uri)],
            token_endpoint_auth_method=method,  # type: ignore[arg-type]
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            scope=scope,
            client_name=self.cfg.client_name,
        )
        url = str(asm.registration_endpoint)
        await self._safe(url, check)
        try:
            response = await http.post(
                url, json=metadata.model_dump(by_alias=True, mode="json", exclude_none=True)
            )
        except httpx.HTTPError as exc:
            raise OAuthError("registration_failed", f"cannot reach {url}: {exc}") from exc
        if response.status_code not in (200, 201):
            raise OAuthError(
                "registration_failed", f"client registration failed: {_error_text(response)}"
            )
        try:
            body = response.json()
            client_id = body["client_id"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OAuthError("registration_failed", "invalid client registration response") from exc
        secret = body.get("client_secret")
        return _Client(
            client_id=str(client_id),
            client_secret=secret,
            auth_method=body.get("token_endpoint_auth_method") or (method if secret else "none"),
            secret_expires_at=body.get("client_secret_expires_at"),
        )

    async def pending(self, pending_id: UUID) -> tuple[McpOAuthPending, str]:
        """The pending authorization behind a launch link, and the provider URL it leads
        to; not used up. Raises OAuthError("invalid_state") if gone or expired."""
        async with self.sessionmaker() as db:
            row = await db.get(McpOAuthPending, pending_id)
        if row is None or row.expires_at <= _now():
            raise OAuthError("invalid_state", _GONE)
        return row, _Flow(**json.loads(decrypt(row.flow_ciphertext))).authorization_url

    # --- step 2 -----------------------------------------------------------------

    async def take_pending(self, state: str) -> tuple[McpOAuthPending, _Flow]:
        """Remove and return the pending authorization for this state. Raises
        OAuthError("invalid_state") if there is none, or it expired."""
        async with self.sessionmaker() as db:
            row = await db.scalar(
                delete(McpOAuthPending)
                .where(McpOAuthPending.state_hash == hash_token(state))
                .returning(McpOAuthPending)
            )
            await db.commit()
        if row is None or row.expires_at <= _now():
            raise OAuthError("invalid_state", _GONE)
        return row, _Flow(**json.loads(decrypt(row.flow_ciphertext)))

    async def finish(
        self, state: str, code: str, *, allow: Callable[[UUID], bool] | None = None
    ) -> Connected:
        """Exchange the code from the callback for tokens and store them.

        allow: given the id of the user who started the flow, says whether this
        callback may complete it (the browser's signed-in user is that user). The
        pending flow is used up either way, so a refused attempt can't be retried."""
        pending, flow = await self.take_pending(state)
        if allow is not None and not allow(pending.user_id):
            raise OAuthError(
                "wrong_browser",
                "this approval came back to a browser that isn't signed in as the account "
                "that asked for it; start again from your own account",
            )
        client = _Client(**flow.client)
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "code_verifier": flow.verifier,
        }
        if flow.resource:
            data["resource"] = flow.resource
        token = await self._token_request(flow.token_endpoint, client, data, flow.check)
        if token.refresh_token is None:
            log.info("%s issued no refresh token; the user reconnects when it expires", flow.issuer)
        values = {
            "user_id": pending.user_id,
            "server": pending.server,
            "server_url": flow.server_url,
            "issuer": flow.issuer,
            "token_endpoint": flow.token_endpoint,
            "resource": flow.resource,
            "scope": token.scope or flow.scope,
            "client_ciphertext": encrypt(json.dumps(asdict(client))),
            "token_ciphertext": _seal(token, None),
            "expires_at": _expiry(token),
        }
        stmt = insert(McpOAuthToken).values(**values)
        stmt = stmt.on_conflict_do_update(
            constraint="uq_mcp_oauth_tokens_user_id",
            set_={k: stmt.excluded[k] for k in values if k not in ("user_id", "server")},
        )
        async with self.sessionmaker() as db:
            await db.execute(stmt)
            await db.commit()
        return Connected(pending.user_id, pending.server)

    async def _token_request(
        self, endpoint: str, client: _Client, data: dict[str, str], check: bool
    ) -> OAuthToken:
        await self._safe(endpoint, check)
        headers = {"Accept": "application/json"}
        if client.auth_method == "client_secret_basic" and client.client_secret:
            raw = f"{quote(client.client_id, safe='')}:{quote(client.client_secret, safe='')}"
            headers["Authorization"] = "Basic " + base64.b64encode(raw.encode()).decode()
        else:
            data = {**data, "client_id": client.client_id}
            if client.auth_method == "client_secret_post" and client.client_secret:
                data["client_secret"] = client.client_secret
        async with self._http(check) as http:
            try:
                response = await http.post(endpoint, data=data, headers=headers)
            except httpx.HTTPError as exc:
                raise OAuthError("token_unavailable", f"cannot reach {endpoint}: {exc}") from exc
        if response.status_code != 200:
            code = "token_rejected" if response.status_code in (400, 401) else "token_unavailable"
            raise OAuthError(code, f"token request failed: {_error_text(response)}")
        try:
            token = OAuthToken.model_validate_json(response.content)
        except ValidationError as exc:
            raise OAuthError("token_unavailable", "invalid token response") from exc
        if token.token_type.lower() != "bearer":
            raise OAuthError("token_unavailable", f"unsupported token type {token.token_type}")
        return token

    # --- using the token --------------------------------------------------------

    async def access_token(
        self,
        user_id: UUID,
        server: str,
        server_url: str,
        *,
        check: bool = False,
        min_valid: float = REFRESH_MARGIN,
        rejected: str | None = None,
    ) -> str | None:
        """A bearer token for this server, valid for at least `min_valid` seconds when
        its expiry is known. None if the user isn't connected (or the server's URL
        changed since). Raises OAuthError when a refresh fails: "token_rejected" means
        the user must connect again, and the stored token is dropped.

        rejected: a token the server just refused (401). It is refreshed even if it
        hasn't expired, unless the stored token is already a newer one, so many
        requests refused at once refresh only once."""

        def usable(row: McpOAuthToken, token: str) -> bool:
            return not _stale(row, min_valid) and token != rejected

        row = await self._row(user_id, server)
        if row is None or row.token_ciphertext is None or row.server_url != server_url:
            return None
        current = json.loads(decrypt(row.token_ciphertext))["access_token"]
        if usable(row, current):
            return current
        # The lock stops this worker's runs from refreshing together; the claim on the
        # row (refreshing_until) stops other workers'. A run that loses waits for the
        # winner's new token instead of spending the refresh token a second time.
        lock = self._locks.setdefault((user_id, server), asyncio.Lock())
        async with lock:
            deadline = time.monotonic() + CLAIM_SECONDS
            while True:
                row = await self._row(user_id, server)  # another run may have refreshed it
                if row is None or row.token_ciphertext is None or row.server_url != server_url:
                    return None
                stored = json.loads(decrypt(row.token_ciphertext))
                if usable(row, stored["access_token"]):
                    return stored["access_token"]
                if not stored.get("refresh_token"):
                    await self._drop_token(row.id)
                    raise OAuthError("token_rejected", "the token expired; connect again")
                if await self._claim(row.id):
                    break
                if time.monotonic() > deadline:
                    raise OAuthError(
                        "token_unavailable", "another worker is still refreshing this token"
                    )
                await asyncio.sleep(CLAIM_POLL)
            try:
                return await self._refresh(row, stored, check)
            finally:
                await self._unclaim(row.id)

    async def _refresh(self, row: McpOAuthToken, stored: dict[str, Any], check: bool) -> str:
        data = {"grant_type": "refresh_token", "refresh_token": stored["refresh_token"]}
        if row.resource:
            data["resource"] = row.resource
        client = _Client(**json.loads(decrypt(row.client_ciphertext)))
        try:
            token = await self._token_request(row.token_endpoint, client, data, check)
        except OAuthError as exc:
            if exc.code == "token_rejected":
                await self._drop_token(row.id)
            raise
        async with self.sessionmaker() as db:
            fresh = await db.get(McpOAuthToken, row.id)
            if fresh is not None:
                fresh.token_ciphertext = _seal(token, stored.get("refresh_token"))
                fresh.expires_at = _expiry(token)
                if token.scope:
                    fresh.scope = token.scope
                await db.commit()
        return token.access_token

    async def _claim(self, row_id: UUID) -> bool:
        """Claim the right to refresh this token, unless a live claim exists."""
        now = _now()
        async with self.sessionmaker() as db:
            got = await db.scalar(
                update(McpOAuthToken)
                .where(
                    McpOAuthToken.id == row_id,
                    or_(
                        McpOAuthToken.refreshing_until.is_(None),
                        McpOAuthToken.refreshing_until < now,
                    ),
                )
                .values(refreshing_until=now + timedelta(seconds=CLAIM_SECONDS))
                .returning(McpOAuthToken.id)
            )
            await db.commit()
        return got is not None

    async def _unclaim(self, row_id: UUID) -> None:
        async with self.sessionmaker() as db:
            await db.execute(
                update(McpOAuthToken)
                .where(McpOAuthToken.id == row_id)
                .values(refreshing_until=None)
            )
            await db.commit()

    async def _row(self, user_id: UUID, server: str) -> McpOAuthToken | None:
        async with self.sessionmaker() as db:
            return await db.scalar(
                select(McpOAuthToken).where(
                    McpOAuthToken.user_id == user_id, McpOAuthToken.server == server
                )
            )

    async def _drop_token(self, row_id: UUID) -> None:
        """Forget the tokens but keep the client registration for the next connect."""
        async with self.sessionmaker() as db:
            row = await db.get(McpOAuthToken, row_id)
            if row is not None:
                row.token_ciphertext = None
                row.expires_at = None
                await db.commit()

    async def connected(self, user_id: UUID) -> dict[str, str]:
        """server -> the URL its token is for, for each server the user has a token for."""
        async with self.sessionmaker() as db:
            rows = await db.execute(
                select(McpOAuthToken.server, McpOAuthToken.server_url).where(
                    McpOAuthToken.user_id == user_id, McpOAuthToken.token_ciphertext.is_not(None)
                )
            )
            return {server: url for server, url in rows}

    async def disconnect(self, db: AsyncSession, user_id: UUID, server: str) -> None:
        """Delete the user's tokens and client registration for this server (caller commits)."""
        await db.execute(
            delete(McpOAuthToken).where(
                McpOAuthToken.user_id == user_id, McpOAuthToken.server == server
            )
        )
        await db.execute(
            delete(McpOAuthPending).where(
                McpOAuthPending.user_id == user_id, McpOAuthPending.server == server
            )
        )


class BearerAuth(httpx.Auth):
    """Sends the user's current token with every request to an MCP server, and on a
    401 refreshes it once and retries. Tools keep their connection for as long as
    they are cached, and a run can outlast a token: this way neither matters."""

    requires_request_body = True  # read the body first, so the retry can resend it

    def __init__(self, oauth: McpOAuth, user_id: UUID, server: str, url: str, check: bool):
        self.oauth = oauth
        self.user_id = user_id
        self.server = server
        self.url = url
        self.check = check

    async def _token(self, rejected: str | None = None) -> str | None:
        try:
            return await self.oauth.access_token(
                self.user_id, self.server, self.url, check=self.check, rejected=rejected
            )
        except OAuthError as exc:
            log.warning("OAuth token for %s unavailable: %s", self.server, exc)
            return None

    async def async_auth_flow(self, request: httpx.Request):  # type: ignore[override]
        token = await self._token()
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401 and token:
            fresh = await self._token(rejected=token)
            if fresh and fresh != token:
                request.headers["Authorization"] = f"Bearer {fresh}"
                yield request

    def sync_auth_flow(self, request: httpx.Request):  # type: ignore[override]
        raise RuntimeError("BearerAuth works with async clients only")


def _seal(token: OAuthToken, old_refresh: str | None) -> bytes:
    """Encrypt the tokens, keeping the old refresh token if the server didn't rotate it."""
    return encrypt(
        json.dumps(
            {
                "access_token": token.access_token,
                "refresh_token": token.refresh_token or old_refresh,
            }
        )
    )


def _expiry(token: OAuthToken) -> datetime | None:
    return _now() + timedelta(seconds=int(token.expires_in)) if token.expires_in else None


def _stale(row: McpOAuthToken, min_valid: float) -> bool:
    return row.expires_at is not None and row.expires_at <= _now() + timedelta(seconds=min_valid)
