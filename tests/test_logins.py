"""Failed sign-ins are limited per (username, address), per address and per username."""

import random
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import delete, func, or_, select, update

from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import HarnessConfig, LoginLimitsConfig
from harness.db import SessionLocal
from harness.logins import LoginThrottled, retry_after, sign_in
from harness.policy import PolicyGate
from harness.security import hash_password
from harness.storage import LoginFailure, User
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools

LIMITS = LoginLimitsConfig(window_seconds=600, per_user_ip=3, per_ip=5, per_user=4)


@pytest.fixture
async def account():
    """(username, password) of a new user; its failures and any made from TEST-NET
    addresses by this test are removed afterwards."""
    name, password = f"test-{uuid.uuid4().hex[:8]}", "right-pw"
    async with SessionLocal() as db:
        db.add(User(username=name, password_hash=hash_password(password)))
        await db.commit()
    used: list[str] = []
    yield name, password, used
    async with SessionLocal() as db:
        await db.execute(
            delete(LoginFailure).where(
                or_(LoginFailure.username == name, LoginFailure.ip.in_(used))
            )
        )
        await db.execute(delete(User).where(User.username == name))
        await db.commit()


def new_ip(used: list[str]) -> str:
    ip = f"198.51.100.{random.randint(1, 254)}.{uuid.uuid4().hex[:6]}"  # unique per test
    used.append(ip)
    return ip


async def attempt(name, password, ip, limits=LIMITS):
    async with SessionLocal() as db:
        return await sign_in(db, limits, name, password, ip)


async def test_guessing_one_account_from_one_address_is_blocked(account):
    name, password, used = account
    ip = new_ip(used)
    for _ in range(3):
        assert await attempt(name, "wrong", ip) is None
    with pytest.raises(LoginThrottled) as err:
        await attempt(name, password, ip)  # blocked even with the right password
    assert 590 <= err.value.retry_after <= 600
    # The owner, from somewhere else, still gets in.
    assert (await attempt(name, password, new_ip(used))).username == name


async def test_success_clears_failures_from_that_address(account):
    name, password, used = account
    ip = new_ip(used)
    for _ in range(2):
        await attempt(name, "wrong", ip)
    assert await attempt(name, password, ip) is not None
    for _ in range(2):
        await attempt(name, "wrong", ip)
    assert await attempt(name, password, ip) is not None


async def test_spraying_many_accounts_from_one_address_is_blocked(account):
    name, password, used = account
    ip = new_ip(used)
    for _ in range(5):
        await attempt(f"nobody-{uuid.uuid4().hex[:6]}", "guess", ip)
    with pytest.raises(LoginThrottled):
        await attempt(name, password, ip)
    async with SessionLocal() as db:  # the failed names are cleaned up by address
        assert (
            await db.scalar(
                select(func.count()).select_from(LoginFailure).where(LoginFailure.ip == ip)
            )
            == 5
        )


async def test_one_account_guessed_from_many_addresses_is_blocked(account):
    name, password, used = account
    for _ in range(4):
        await attempt(name, "wrong", new_ip(used))
    with pytest.raises(LoginThrottled):
        await attempt(name.upper(), password, new_ip(used))  # usernames counted lowercased


async def test_failures_expire_with_the_window(account):
    name, password, used = account
    ip = new_ip(used)
    for _ in range(3):
        await attempt(name, "wrong", ip)
    async with SessionLocal() as db:
        await db.execute(
            update(LoginFailure)
            .where(LoginFailure.username == name)
            .values(failed_at=datetime.now(UTC) - timedelta(seconds=595))
        )
        await db.commit()
        assert 1 <= await retry_after(db, LIMITS, name, ip) <= 5
        await db.execute(
            update(LoginFailure)
            .where(LoginFailure.username == name)
            .values(failed_at=datetime.now(UTC) - timedelta(seconds=601))
        )
        await db.commit()
        assert await retry_after(db, LIMITS, name, ip) is None
    assert await attempt(name, password, ip) is not None


async def test_switched_off_counts_nothing(account):
    name, _, used = account
    off = LoginLimitsConfig(enabled=False, per_user_ip=1)
    ip = new_ip(used)
    for _ in range(3):
        assert await attempt(name, "wrong", ip, off) is None
    async with SessionLocal() as db:
        assert (
            await db.scalar(
                select(func.count()).select_from(LoginFailure).where(LoginFailure.ip == ip)
            )
            == 0
        )


@pytest.fixture
async def client(account):
    cfg = HarnessConfig.model_validate(
        {"models": {"default": "fake/model"}, "login_limits": LIMITS.model_dump()}
    )
    registry = ToolRegistry()
    app.state.harness = Harness(
        runtime=None,  # type: ignore[arg-type]
        registry=registry,
        gate=PolicyGate(cfg, SessionLocal),
        mcp=McpTools(registry, cfg, SessionLocal),
    )
    ip = new_ip(account[2])
    transport = httpx.ASGITransport(app=app, client=(ip, 4000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    del app.state.harness


async def test_api_login_answers_429_with_retry_after(client, account):
    name, password, _ = account
    r = await client.post("/auth/login", json={"username": name, "password": password})
    assert r.status_code == 200 and r.json()["access_token"]
    for _ in range(3):
        r = await client.post("/auth/login", json={"username": name, "password": "wrong"})
        assert r.status_code == 401
    r = await client.post("/auth/login", json={"username": name, "password": password})
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) == r.json()["retry_after"] > 0
