"""Identity: who is calling?

SWITCH 1 (multi_user):
  OFF -> every caller is the built-in admin user.
  ON  -> callers send `Authorization: Bearer <token>` from POST /auth/login.

Tokens have a scope: API_SCOPE for bearer tokens, BROWSER_SCOPE for the OAuth pages'
cookie, LOGIN_CODE_SCOPE for the one-time code a Google sign-in hands the web app.
Each is only accepted where its scope is.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from uuid import UUID

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from harness.config import get_config, get_settings
from harness.db import get_db
from harness.security import hash_password, hash_token, new_token, verify_password
from harness.storage import AuthToken, User

API_SCOPE = "api"
BROWSER_SCOPE = "browser"
LOGIN_CODE_SCOPE = "login_code"  # Google sign-in -> web app: exchanged once for an api token


@dataclass(frozen=True)
class Identity:
    user_id: UUID
    username: str
    is_admin: bool
    can_add_mcp_servers: bool = False
    model: str | None = None  # the user's preferred model id


def _identity(user: User) -> Identity:
    return Identity(
        user_id=user.id,
        username=user.username,
        is_admin=user.is_admin,
        can_add_mcp_servers=user.can_add_mcp_servers,
        model=user.model,
    )


async def ensure_admin(db: AsyncSession) -> User:
    """Create the built-in admin user if it does not exist."""
    settings = get_settings()
    user = await db.scalar(select(User).where(User.username == settings.admin_username))
    if user is None:
        user = User(
            username=settings.admin_username,
            password_hash=hash_password(settings.admin_password),
            is_admin=True,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
    return user


@cache
def _dummy_hash() -> str:
    return hash_password(secrets.token_urlsafe(16))


async def authenticate(db: AsyncSession, username: str, password: str) -> User | None:
    """The user if the password is right. Doesn't limit attempts: sign in through
    logins.sign_in. An unknown user still costs one hash check, so the response time
    doesn't say which usernames exist."""
    user = await db.scalar(select(User).where(User.username == username))
    if user is None or not user.password_hash:
        verify_password(_dummy_hash(), password)
        return None
    return user if verify_password(user.password_hash, password) else None


async def issue_token(
    db: AsyncSession, user_id: UUID, scope: str = API_SCOPE, ttl: timedelta | None = None
) -> str:
    """A new login token for this user (commits); only its SHA-256 is stored."""
    token, digest = new_token()
    ttl = ttl or timedelta(hours=get_settings().session_ttl_hours)
    db.add(
        AuthToken(
            user_id=user_id, token_hash=digest, scope=scope, expires_at=datetime.now(UTC) + ttl
        )
    )
    await db.commit()
    return token


async def token_user(db: AsyncSession, token: str, scope: str) -> User | None:
    """The user a live token of this scope belongs to, or None."""
    row = await db.execute(
        select(User)
        .join(AuthToken, AuthToken.user_id == User.id)
        .where(
            AuthToken.token_hash == hash_token(token),
            AuthToken.scope == scope,
            AuthToken.expires_at > datetime.now(UTC),
        )
    )
    return row.scalar_one_or_none()


async def take_token(db: AsyncSession, token: str, scope: str) -> UUID | None:
    """Use up a one-time token (LOGIN_CODE_SCOPE): delete it and return its user, or
    None if it is unknown, expired or already used. Commits."""
    user_id = await db.scalar(
        delete(AuthToken)
        .where(
            AuthToken.token_hash == hash_token(token),
            AuthToken.scope == scope,
            AuthToken.expires_at > datetime.now(UTC),
        )
        .returning(AuthToken.user_id)
    )
    await db.commit()
    return user_id


async def current_identity(
    db: AsyncSession = Depends(get_db),
    authorization: str | None = Header(default=None),
) -> Identity:
    if not get_config().switches.multi_user:
        return _identity(await ensure_admin(db))

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    user = await token_user(db, authorization.split(" ", 1)[1].strip(), API_SCOPE)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token")
    return _identity(user)
