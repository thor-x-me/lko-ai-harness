"""MCP servers: the admin's catalog, and servers users add for themselves.

Catalog (`mcp_servers` in harness.yaml). Each entry is a langchain-mcp-adapters
connection, plus optional `title` and `description` for listing. Two kinds:

- shared: no `${cred:NAME}` in it. Loaded once at startup into the ToolRegistry;
  every user gets its tools.
- per-user: has `${cred:NAME}` placeholders. For each run they are filled from
  the user's credential NAME, else the shared credential (user_id NULL, set with
  PUT /admin/credentials/{name}), else, with multi_user off only, the environment
  variable NAME. A user is connected once every placeholder resolves.

  With multi_user on, the environment fallback is ignored: one operator token in
  .env would otherwise let every user act as that account. Sharing a credential
  with everyone is then a deliberate admin action (the shared row).

- OAuth: `auth: oauth` (optionally `oauth: {client_id, client_secret, scopes}` for a
  client the admin registered). Per-user too: each user approves access once
  (tools/oauth.py), and each run sends their token as `Authorization: Bearer`.

Custom (`user_mcp_servers` table): remote servers (streamable_http/sse) a user
added; only that user's runs see them. URLs must resolve to public addresses
unless `custom_mcp_servers.allow_private_networks` is on, and their connections go
through tools/netguard.py, which checks the address each connection is made to.
They authenticate with static headers, or with OAuth (`auth = "oauth"`).

A server that needs OAuth but has no usable token is left out of the run, and
`last_error` says to connect it.

Per-user tools are loaded on demand and cached per (user, server, connection),
so a run doesn't reconnect to every server each turn, and a dead server is
retried only after ERROR_TTL.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from langchain_core.tools import BaseTool
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import HarnessConfig, get_settings
from harness.security import decrypt
from harness.storage import Credential, UserMcpServer
from harness.tools.netguard import public_addresses, public_http_client
from harness.tools.oauth import BearerAuth, McpOAuth, OAuthError, PresetClient
from harness.tools.registry import RegisteredTool, ToolRegistry, register

log = logging.getLogger(__name__)

META_KEYS = {"title", "description", "auth", "oauth"}
CRED_REF = re.compile(r"\$\{cred:(\w+)\}")
# Server names become the `server` in `server__tool`, so no dots and no "__".
SERVER_NAME = re.compile(r"^[a-z][a-z0-9-]{0,39}$")
LOAD_TIMEOUT = 15.0
CACHE_TTL = 300.0
ERROR_TTL = 30.0
# Connection keys that aren't part of what a connection is: objects, not settings.
NOT_FINGERPRINTED = ("auth", "httpx_client_factory")


@dataclass(frozen=True)
class CatalogEntry:
    key: str
    title: str
    description: str
    connection: dict[str, Any]
    credentials: tuple[str, ...]  # names of ${cred:NAME} placeholders; empty = shared
    uses_oauth: bool = False
    oauth_client: PresetClient | None = None  # None: dynamic client registration

    @property
    def per_user(self) -> bool:
        return bool(self.credentials) or self.uses_oauth


def parse_catalog(servers: dict[str, dict[str, Any]]) -> dict[str, CatalogEntry]:
    catalog = {}
    for key, raw in servers.items():
        connection = {k: v for k, v in raw.items() if k not in META_KEYS}
        names = tuple(dict.fromkeys(CRED_REF.findall(json.dumps(connection))))
        auth = raw.get("auth")
        if auth not in (None, "oauth"):
            raise ValueError(f"mcp_servers.{key}.auth must be oauth or left out, not {auth!r}")
        preset = None
        if auth == "oauth":
            if connection.get("transport") not in ("streamable_http", "sse", "http"):
                raise ValueError(f"mcp_servers.{key}: auth: oauth needs a remote transport")
            if (oauth := raw.get("oauth") or {}).get("client_id"):
                preset = PresetClient(
                    client_id=str(oauth["client_id"]),
                    client_secret=oauth.get("client_secret") or None,
                    scopes=tuple(oauth.get("scopes") or ()),
                )
        catalog[key] = CatalogEntry(
            key=key,
            title=raw.get("title", key),
            description=raw.get("description", ""),
            connection=connection,
            credentials=names,
            uses_oauth=auth == "oauth",
            oauth_client=preset,
        )
    return catalog


def with_auth(connection: dict[str, Any], auth: Any) -> dict[str, Any]:
    """The connection with `auth` (an httpx.Auth) in place of any Authorization header."""
    headers = {
        k: v for k, v in (connection.get("headers") or {}).items() if k.lower() != "authorization"
    }
    return {**connection, "headers": headers, "auth": auth}


def fill_credentials(value: Any, creds: dict[str, str]) -> Any:
    if isinstance(value, str):
        return CRED_REF.sub(lambda m: creds[m.group(1)], value)
    if isinstance(value, dict):
        return {k: fill_credentials(v, creds) for k, v in value.items()}
    if isinstance(value, list):
        return [fill_credentials(v, creds) for v in value]
    return value


async def check_url(url: str, *, allow_private: bool) -> None:
    """Refuse URLs a user shouldn't make this host connect to. Raises ValueError."""
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError("url must be an http(s) URL with a host")
    if allow_private:
        return
    port = parts.port or (443 if parts.scheme == "https" else 80)
    # A clear error up front. Connections are checked again as they are made
    # (netguard), since the name may resolve differently by then.
    await public_addresses(parts.hostname, port)


async def load_server_tools(name: str, connection: dict[str, Any]) -> list[BaseTool]:
    """Connect to one MCP server and list its tools (raw names)."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({name: connection})  # type: ignore[dict-item]
    async with asyncio.timeout(LOAD_TIMEOUT):
        return await client.get_tools(server_name=name)


def custom_connection(row: UserMcpServer) -> dict[str, Any]:
    conn: dict[str, Any] = {"transport": row.transport, "url": row.url}
    if row.headers_ciphertext:
        conn["headers"] = json.loads(decrypt(row.headers_ciphertext))
    return conn


def _fingerprint(connection: dict[str, Any]) -> str:
    settings = {k: v for k, v in connection.items() if k not in NOT_FINGERPRINTED}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class _Cached:
    expires: float
    tools: list[RegisteredTool]
    error: str | None


class McpTools:
    """Resolves the tools one user's run may use: shared + per-user catalog + user-added."""

    def __init__(
        self,
        registry: ToolRegistry,
        cfg: HarnessConfig,
        sessionmaker: async_sessionmaker[AsyncSession],
        oauth: McpOAuth | None = None,
    ):
        self.registry = registry
        self.cfg = cfg
        self.sessionmaker = sessionmaker
        self.catalog = parse_catalog(cfg.mcp_servers)
        self._cache: dict[tuple[UUID, str, str], _Cached] = {}
        self._auth_errors: dict[tuple[UUID, str], str] = {}
        self.oauth = oauth or McpOAuth(
            cfg.mcp_oauth,
            sessionmaker,
            base_url=get_settings().public_base_url,
            check_url=self.check_user_url,
            allow_private=cfg.custom_mcp_servers.allow_private_networks,
        )
        if ignored := self.ignored_env_credentials():
            log.warning(
                "multi_user is on, so these environment variables are not used as MCP "
                "credentials: %s. Users connect with their own, or an admin shares one "
                "with PUT /admin/credentials/{name}.",
                ", ".join(ignored),
            )

    @property
    def env_fallback(self) -> bool:
        """Fill missing credentials from the environment? Only for a single user."""
        return not self.cfg.switches.multi_user

    def ignored_env_credentials(self) -> list[str]:
        """Catalog credential names set in the environment but ignored (multi_user on)."""
        if self.env_fallback:
            return []
        names = {n for e in self.catalog.values() for n in e.credentials}
        return sorted(n for n in names if os.environ.get(n))

    async def check_user_url(self, url: str) -> None:
        """check_url with this config's policy for servers users add (raises ValueError)."""
        await check_url(url, allow_private=self.cfg.custom_mcp_servers.allow_private_networks)

    def shared_connections(self) -> dict[str, dict[str, Any]]:
        """Catalog entries every user shares; bootstrap loads these into the registry."""
        return {k: e.connection for k, e in self.catalog.items() if not e.per_user}

    def reserved(self, name: str) -> bool:
        return name in ("local", "skills") or name in self.catalog

    async def resolve_credentials(
        self, db: AsyncSession, user_id: UUID, names: set[str] | tuple[str, ...]
    ) -> dict[str, tuple[str, str]]:
        """name -> (value, source) for each name that resolves. Source is "own",
        "shared" (user_id NULL) or "env" (multi_user off only), in that order."""
        found: dict[str, tuple[str, str]] = {}
        if names:
            rows = await db.scalars(
                select(Credential).where(
                    Credential.name.in_(names),
                    or_(Credential.user_id == user_id, Credential.user_id.is_(None)),
                )
            )
            # Shared rows first, so the user's own row overwrites them.
            for row in sorted(rows, key=lambda r: r.user_id is not None):
                source = "shared" if row.user_id is None else "own"
                found[row.name] = (decrypt(row.ciphertext), source)
        if self.env_fallback:
            for name in names:
                if name not in found and os.environ.get(name):
                    found[name] = (os.environ[name], "env")
        return found

    async def credentials(
        self, db: AsyncSession, user_id: UUID, names: set[str] | tuple[str, ...]
    ) -> dict[str, str]:
        """Resolved credential values by name (see resolve_credentials)."""
        resolved = await self.resolve_credentials(db, user_id, names)
        return {name: value for name, (value, _) in resolved.items()}

    async def connections_for(
        self, user_id: UUID, *, own_servers: bool
    ) -> list[tuple[str, dict[str, Any], bool]]:
        """(server, connection, user_added) for each per-user server this user can reach.

        own_servers: PolicyGate.own_servers_allowed for this user; their own servers
        are skipped without it.
        """
        per_user = [e for e in self.catalog.values() if e.per_user]
        async with self.sessionmaker() as db:
            needed = {n for e in per_user for n in e.credentials}
            creds = await self.credentials(db, user_id, needed)
            rows = []
            if own_servers and self.cfg.custom_mcp_servers.enabled:
                rows = list(
                    await db.scalars(
                        select(UserMcpServer).where(
                            UserMcpServer.user_id == user_id, UserMcpServer.enabled
                        )
                    )
                )
            # (server, connection, user_added, needs a token)
            found = [
                (e.key, fill_credentials(e.connection, creds), False, e.uses_oauth)
                for e in per_user
                if all(n in creds for n in e.credentials)
            ]
            for row in rows:
                if (
                    self.reserved(row.name)
                    or row.transport not in self.cfg.custom_mcp_servers.transports
                ):
                    log.warning("skipping user MCP server %s (%s): not allowed", row.name, row.id)
                    continue
                found.append((row.name, custom_connection(row), True, row.auth == "oauth"))
        # Tokens are fetched after the DB session closes: a refresh is a network call.
        authorized = await asyncio.gather(
            *(
                self.authorize(user_id, name, conn, ua) if oauth else _same(conn)
                for name, conn, ua, oauth in found
            )
        )
        return [
            (name, conn, ua)
            for (name, _, ua, _), conn in zip(found, authorized, strict=True)
            if conn is not None
        ]

    async def authorize(
        self, user_id: UUID, name: str, connection: dict[str, Any], user_added: bool
    ) -> dict[str, Any] | None:
        """The connection, sending the user's OAuth token with each request (refreshed
        when the server refuses it), or None if they have no usable token (reason in
        last_error)."""
        try:
            token = await self.oauth.access_token(
                user_id, name, connection["url"], check=user_added
            )
        except OAuthError as exc:
            log.warning("OAuth token for %s unavailable for user %s: %s", name, user_id, exc)
            self._auth_errors[(user_id, name)] = f"{exc}"
            return None
        if token is None:
            self._auth_errors[(user_id, name)] = "not connected: authorize access with OAuth"
            return None
        self._auth_errors.pop((user_id, name), None)
        return with_auth(
            connection, BearerAuth(self.oauth, user_id, name, connection["url"], user_added)
        )

    async def tools_for(self, user_id: UUID, *, own_servers: bool) -> list[RegisteredTool]:
        conns = await self.connections_for(user_id, own_servers=own_servers)
        batches = await asyncio.gather(
            *(self._load_cached(user_id, name, conn, ua) for name, conn, ua in conns)
        )
        tools = self.registry.all()
        for batch in batches:
            tools.extend(batch)
        return tools

    async def probe(
        self, name: str, connection: dict[str, Any], *, user_added: bool
    ) -> list[RegisteredTool]:
        """Connect and list tools; raises on failure. Used to test a server before saving it."""
        if user_added and not self.cfg.custom_mcp_servers.allow_private_networks:
            await check_url(connection["url"], allow_private=False)
            # Every connection, now and for each tool call, checks the address it
            # connects to: the name could resolve elsewhere later (DNS rebinding).
            connection = {**connection, "httpx_client_factory": public_http_client}
        tools = await load_server_tools(name, connection)
        return [register(name, t, user_added=user_added) for t in tools]

    async def _load_cached(
        self, user_id: UUID, name: str, connection: dict[str, Any], user_added: bool
    ) -> list[RegisteredTool]:
        key = (user_id, name, _fingerprint(connection))
        hit = self._cache.get(key)
        if hit and hit.expires > time.monotonic():
            return hit.tools
        try:
            tools = await self.probe(name, connection, user_added=user_added)
        except Exception as exc:  # noqa: BLE001
            log.warning("MCP server %s unavailable for user %s: %s", name, user_id, exc)
            self._store(key, [], str(exc) or type(exc).__name__, ERROR_TTL)
            return []
        self._store(key, tools, None, CACHE_TTL)
        return tools

    def _store(self, key: tuple[UUID, str, str], tools, error: str | None, ttl: float) -> None:
        now = time.monotonic()
        for k in [k for k, v in self._cache.items() if v.expires <= now]:
            del self._cache[k]
        self.forget(key[0], key[1])  # an older connection for this server is now stale
        self._cache[key] = _Cached(expires=now + ttl, tools=tools, error=error)

    def forget(self, user_id: UUID, name: str) -> None:
        """Drop cached tools for one of a user's servers (after it changes or is removed)."""
        for k in [k for k in self._cache if k[0] == user_id and k[1] == name]:
            del self._cache[k]
        self._auth_errors.pop((user_id, name), None)

    def last_error(self, user_id: UUID, name: str) -> str | None:
        if error := self._auth_errors.get((user_id, name)):
            return error
        for (uid, server, _), cached in self._cache.items():
            if uid == user_id and server == name:
                return cached.error
        return None


async def _same(value: dict[str, Any]) -> dict[str, Any]:
    return value
