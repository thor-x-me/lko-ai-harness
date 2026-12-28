"""Connections to user-added servers reach public addresses only, checked as they
connect, so a name that resolves elsewhere later (DNS rebinding) is still refused."""

import socket

import httpcore
import httpx
import pytest
from httpcore._backends.auto import AutoBackend

from harness.config import McpOAuthConfig
from harness.db import SessionLocal
from harness.tools import netguard
from harness.tools.mcp import check_url
from harness.tools.netguard import PublicOnlyBackend, public_http_client
from harness.tools.oauth import McpOAuth


@pytest.fixture
def dns(monkeypatch):
    """A fake DNS: answers[host] is a list of answers, one per lookup (the last one
    repeats). Records where connections were actually made."""
    answers: dict[str, list[list[str]]] = {}
    connected: list[str] = []

    async def resolve(host, port):
        if host not in answers:
            raise socket.gaierror("unknown host")
        replies = answers[host]
        ips = replies.pop(0) if len(replies) > 1 else replies[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    async def connect(self, host, port, *args, **kwargs):
        connected.append(host)
        raise httpcore.ConnectError("test: not really connecting")

    monkeypatch.setattr(netguard, "_resolve", resolve)
    monkeypatch.setattr(AutoBackend, "connect_tcp", connect)
    return answers, connected


async def get(url):
    async with public_http_client() as client:
        return await client.get(url)


async def test_a_rebound_name_is_refused_at_connect_time(dns):
    answers, connected = dns
    answers["mcp.example"] = [["1.1.1.1"], ["127.0.0.1"]]  # public, then loopback
    await check_url("https://mcp.example/mcp", allow_private=False)  # passes
    with pytest.raises(httpx.ConnectError, match="non-public address"):
        await get("https://mcp.example/mcp")
    assert connected == []  # never reached the loopback address


async def test_connects_to_the_address_it_checked(dns):
    answers, connected = dns
    answers["mcp.example"] = [["1.1.1.1"]]
    with pytest.raises(httpx.ConnectError, match="not really connecting"):
        await get("https://mcp.example/mcp")
    assert connected == ["1.1.1.1"]  # the checked IP, not the name to resolve again


async def test_any_private_address_among_several_is_refused(dns):
    answers, connected = dns
    answers["mixed.example"] = [["1.1.1.1", "10.0.0.7"]]
    with pytest.raises(httpx.ConnectError, match="10.0.0.7"):
        await get("https://mixed.example/")
    assert connected == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/", "http://169.254.169.254/latest"])
async def test_private_literals_are_refused(url):
    with pytest.raises(httpx.ConnectError, match="non-public"):
        await get(url)


async def test_proxy_settings_are_ignored(dns, monkeypatch):
    answers, connected = dns
    answers["mcp.example"] = [["1.1.1.1"]]
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.1:3128")
    with pytest.raises(httpx.ConnectError):
        await get("https://mcp.example/")
    assert connected == ["1.1.1.1"]  # straight there, not through the proxy


def _backend(client: httpx.AsyncClient):
    return client._transport._pool._network_backend  # type: ignore[attr-defined]


def test_oauth_for_user_added_servers_uses_the_guard():
    def oauth(allow_private=False):
        return McpOAuth(
            McpOAuthConfig(),
            SessionLocal,
            base_url="http://test",
            check_url=lambda url: None,
            allow_private=allow_private,
        )

    assert isinstance(_backend(oauth()._http(check=True)), PublicOnlyBackend)
    assert not isinstance(_backend(oauth()._http(check=False)), PublicOnlyBackend)
    assert not isinstance(_backend(oauth(allow_private=True)._http(check=True)), PublicOnlyBackend)
