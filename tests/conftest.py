"""Shared fixtures."""

import uuid

import pytest
from sqlalchemy import delete

from harness.db import SessionLocal
from harness.identity import Identity
from harness.storage import AgentSession, AuditLog, User


@pytest.fixture
async def user():
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}", is_admin=False)
        db.add(u)
        await db.commit()
        s = AgentSession(user_id=u.id)
        db.add(s)
        await db.commit()
    yield Identity(user_id=u.id, username=u.username, is_admin=False), s.id
    async with SessionLocal() as db:
        await db.execute(delete(AuditLog).where(AuditLog.user_id == u.id))
        await db.execute(delete(User).where(User.id == u.id))
        await db.commit()
