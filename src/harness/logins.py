"""Signing in with a password, with failed attempts limited.

Every password sign-in (POST /auth/login, the OAuth pages' form) goes through
`sign_in`. Failures are kept in `login_failures` for `window_seconds`, so the limits
hold across workers. Three limits apply over that window:

- per_user_ip: one username from one address. Stops guessing one password.
- per_ip: any usernames from one address. Stops trying one password on many accounts.
- per_user: one username from anywhere. Stops a guess spread over many addresses.
  Set high, because anyone can fail sign-ins as someone else: a low value would let
  one client lock a user out.

Past a limit, sign-in raises LoginThrottled before the password is checked, and the
attempt isn't counted, so a block ends when the oldest failure leaves the window. A
success clears that username's failures from that address only, so the account's
owner signing in doesn't reset a guess running elsewhere.

The address is `request.client.host`. Behind a reverse proxy, run uvicorn with
`--proxy-headers --forwarded-allow-ips=<proxy>` so that is the real client's.

Concurrent attempts can each pass the check before any failure is recorded, so a
burst can go past a limit by up to the number of requests in flight.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from fastapi import Request
from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from harness.config import LoginLimitsConfig
from harness.identity import authenticate
from harness.storage import LoginFailure, User


class LoginThrottled(Exception):
    """Too many failed sign-ins; try again after `retry_after` seconds."""

    def __init__(self, retry_after: int):
        super().__init__(f"too many failed sign-ins; try again in {retry_after} seconds")
        self.retry_after = retry_after


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _key(username: str) -> str:
    return username.strip().lower()[:150]


async def retry_after(
    db: AsyncSession, limits: LoginLimitsConfig, username: str, ip: str
) -> int | None:
    """Seconds until this username may try again from this address, or None if now."""
    if not limits.enabled:
        return None
    now = datetime.now(UTC)
    since = now - timedelta(seconds=limits.window_seconds)
    user, pair, addr = (
        LoginFailure.username == _key(username),
        and_(LoginFailure.username == _key(username), LoginFailure.ip == ip),
        LoginFailure.ip == ip,
    )
    row = (
        await db.execute(
            select(
                func.count().filter(pair),
                func.min(LoginFailure.failed_at).filter(pair),
                func.count().filter(addr),
                func.min(LoginFailure.failed_at).filter(addr),
                func.count().filter(user),
                func.min(LoginFailure.failed_at).filter(user),
            ).where(LoginFailure.failed_at > since, or_(user, addr))
        )
    ).one()
    waits = [
        (oldest + timedelta(seconds=limits.window_seconds) - now).total_seconds()
        for count, oldest, limit in (
            (row[0], row[1], limits.per_user_ip),
            (row[2], row[3], limits.per_ip),
            (row[4], row[5], limits.per_user),
        )
        if count >= limit and oldest is not None
    ]
    return max(1, math.ceil(max(waits))) if waits else None


async def sign_in(
    db: AsyncSession, limits: LoginLimitsConfig, username: str, password: str, ip: str
) -> User | None:
    """The user, or None for a wrong username or password (recorded as a failure).
    Raises LoginThrottled while a limit is reached, without checking the password."""
    if (wait := await retry_after(db, limits, username, ip)) is not None:
        raise LoginThrottled(wait)
    user = await authenticate(db, username, password)
    if not limits.enabled:
        return user
    if user is None:
        cutoff = datetime.now(UTC) - timedelta(seconds=limits.window_seconds)
        await db.execute(delete(LoginFailure).where(LoginFailure.failed_at <= cutoff))
        db.add(LoginFailure(username=_key(username), ip=ip[:64]))
    else:
        await db.execute(
            delete(LoginFailure).where(
                LoginFailure.username == _key(username), LoginFailure.ip == ip
            )
        )
    await db.commit()
    return user
