"""Connections that can only reach public addresses, checked when they are made.

Checking a URL's host before connecting isn't enough: the HTTP client resolves the
name again when it connects, and a hostile DNS server can answer with a public
address the first time and 127.0.0.1 or 169.254.169.254 the next (DNS rebinding).
So for servers users add, the check is done inside the connection itself:
`PublicOnlyBackend` resolves the host, refuses if any address isn't public, and
connects to the address it checked. TLS still uses the hostname (SNI and the
certificate check happen above this layer), so HTTPS works as usual.

`public_http_client` has the signature of the MCP SDK's httpx client factory, so it
goes into a connection as `httpx_client_factory`. It ignores proxy environment
variables: a proxy would make the connection somewhere this check can't see.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Iterable

import httpcore
import httpx
from httpcore._backends.auto import AutoBackend

MCP_TIMEOUT = httpx.Timeout(30.0, read=300.0)  # the MCP SDK's defaults


def is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return ip.is_global and not ip.is_multicast


async def public_addresses(host: str, port: int) -> list[str]:
    """The host's addresses, if every one is public. Raises ValueError otherwise, or
    if it doesn't resolve. All must be public, not just one: the client may pick any."""
    try:
        infos = await _resolve(host, port)
    except socket.gaierror as exc:
        raise ValueError(f"cannot resolve {host}") from exc
    found = []
    for *_, sockaddr in infos:
        address = str(sockaddr[0]).split("%")[0]
        if not is_public(ipaddress.ip_address(address)):
            raise ValueError(f"{host} resolves to a non-public address ({address})")
        if address not in found:
            found.append(address)
    if not found:
        raise ValueError(f"cannot resolve {host}")
    return found


async def _resolve(host: str, port: int) -> list[tuple]:
    return await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)


class PublicOnlyBackend(httpcore.AsyncNetworkBackend):
    """httpcore's network backend, connecting only to public addresses."""

    def __init__(self) -> None:
        self._inner = AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109  (httpcore's interface)
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            addresses = await public_addresses(host, port)
        except ValueError as exc:
            raise httpcore.ConnectError(str(exc)) from exc
        last: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address, port, timeout, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        raise last or httpcore.ConnectError(f"cannot connect to {host}")

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):  # noqa: ASYNC109
        raise httpcore.ConnectError("unix sockets are not allowed")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def public_only_transport() -> httpx.AsyncHTTPTransport:
    transport = httpx.AsyncHTTPTransport(trust_env=False)
    pool = transport._pool  # httpx exposes no option for the network backend
    assert isinstance(pool, httpcore.AsyncConnectionPool), "unexpected httpx internals"
    pool._network_backend = PublicOnlyBackend()
    return transport


def public_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """An MCP httpx client factory whose connections reach public addresses only."""
    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout or MCP_TIMEOUT,
        auth=auth,
        transport=public_only_transport(),
        trust_env=False,
        follow_redirects=False,
    )
