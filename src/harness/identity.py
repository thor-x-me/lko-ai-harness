"""Identity: who is calling?

SWITCH 1 (multi_user):
  OFF -> every caller is the built-in admin user.
  ON  -> callers send `Authorization: Bearer <token>` from POST /auth/login.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from harness.config import get_config, get_settings
from harness.db import get_db
from harness.security import hash_password, hash_token, new_token, verify_password
from harness.storage import AuthToken, User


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


async def login(db: AsyncSession, username: str, password: str) -> str:
    user = await db.scalar(select(User).where(User.username == username))
    if user is None or not user.password_hash or not verify_password(user.password_hash, password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid username or password")
    token, digest = new_token()
    ttl = timedelta(hours=get_settings().session_ttl_hours)
    db.add(AuthToken(user_id=user.id, token_hash=digest, expires_at=datetime.now(UTC) + ttl))
    await db.commit()
    return token


async def current_identity(
    db: AsyncSession = Depends(get_db),
    authorization: str | None = Header(default=None),
) -> Identity:
    if not get_config().switches.multi_user:
        return _identity(await ensure_admin(db))

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    digest = hash_token(authorization.split(" ", 1)[1].strip())
    row = await db.execute(
        select(User)
        .join(AuthToken, AuthToken.user_id == User.id)
        .where(AuthToken.token_hash == digest, AuthToken.expires_at > datetime.now(UTC))
    )
    user = row.scalar_one_or_none()
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token")
    return _identity(user)
