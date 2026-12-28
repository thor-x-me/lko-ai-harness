"""One run per session across every worker: a lease row in `session_runs`.

A run takes the lease before it touches the checkpoint and gives it back when it
ends. The lease has a TTL and the holder renews it every RENEW_SECONDS, so a worker
that crashes or hangs frees its sessions within TTL_SECONDS, and a run doesn't pin a
DB connection for its length: each step is a short transaction.

Renewing is also how a run hears it should stop: POST /sessions/{id}/cancel on any
worker sets `cancel_requested`, and the holder's next renewal sees it and calls
`on_cancel(session_id)`, which bootstrap wires to RunManager.cancel. If a renewal
finds the lease gone or taken (this worker stalled past the TTL), the run is
cancelled the same way: another run may own the session now.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.storage import SessionRun

log = logging.getLogger(__name__)

TTL_SECONDS = 30.0
RENEW_SECONDS = 10.0

WORKER_ID = f"{socket.gethostname()[:40]}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _now() -> datetime:
    return datetime.now(UTC)


class Lease:
    """A held lease. Renews itself in the background until released."""

    def __init__(self, leases: RunLeases, session_id: UUID, holder: str):
        self.leases = leases
        self.session_id = session_id
        self.holder = holder
        self._stopping = False
        self._renewer = asyncio.create_task(self._renew())

    async def _renew(self) -> None:
        while True:
            await asyncio.sleep(self.leases.renew_seconds)
            try:
                kept, cancel = await self.leases._renew(self.session_id, self.holder)
            except Exception:  # noqa: BLE001  (the DB is down: try again next time)
                log.exception("could not renew the run lease of session %s", self.session_id)
                continue
            if not kept:
                log.warning("lost the run lease of session %s; stopping its run", self.session_id)
            if (not kept or cancel) and not self._stopping and self.leases.on_cancel:
                self._stopping = True
                # A task of its own: on_cancel waits for the run to end, and the run
                # ending releases this lease, which cancels this task.
                asyncio.create_task(self.leases.on_cancel(self.session_id))  # noqa: RUF006
            if not kept:
                return

    async def release(self) -> None:
        self._renewer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._renewer
        await self.leases._release(self.session_id, self.holder)


class RunLeases:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        worker_id: str = WORKER_ID,
        ttl_seconds: float = TTL_SECONDS,
        renew_seconds: float = RENEW_SECONDS,
    ):
        self.sessionmaker = sessionmaker
        self.worker_id = worker_id
        self.ttl = timedelta(seconds=ttl_seconds)
        self.renew_seconds = renew_seconds
        # Called with a session id when its run should stop (set by bootstrap).
        self.on_cancel: Callable[[UUID], Awaitable[object]] | None = None

    async def acquire(self, session_id: UUID) -> Lease | None:
        """Take the session's lease, or None if a live one is held elsewhere."""
        holder = f"{self.worker_id}:{uuid.uuid4().hex[:8]}"
        stmt = insert(SessionRun).values(
            session_id=session_id, holder=holder, expires_at=_now() + self.ttl
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[SessionRun.session_id],
            set_={
                "holder": stmt.excluded.holder,
                "expires_at": stmt.excluded.expires_at,
                "cancel_requested": False,
                "started_at": stmt.excluded.started_at,
            },
            where=SessionRun.expires_at <= _now(),  # only over an expired lease
        ).returning(SessionRun.holder)
        async with self.sessionmaker() as db:
            got = await db.scalar(stmt)
            await db.commit()
        return Lease(self, session_id, holder) if got == holder else None

    async def held(self, session_id: UUID) -> bool:
        """Is a run going on this session, on any worker?"""
        async with self.sessionmaker() as db:
            row = await db.scalar(
                select(SessionRun.holder).where(
                    SessionRun.session_id == session_id, SessionRun.expires_at > _now()
                )
            )
        return row is not None

    async def request_cancel(self, session_id: UUID) -> bool:
        """Ask the holder to stop the run. False if no run is going."""
        async with self.sessionmaker() as db:
            hit = await db.scalar(
                update(SessionRun)
                .where(SessionRun.session_id == session_id, SessionRun.expires_at > _now())
                .values(cancel_requested=True)
                .returning(SessionRun.holder)
            )
            await db.commit()
        return hit is not None

    async def _renew(self, session_id: UUID, holder: str) -> tuple[bool, bool]:
        """(still held, cancel requested)."""
        async with self.sessionmaker() as db:
            cancel = await db.scalar(
                update(SessionRun)
                .where(SessionRun.session_id == session_id, SessionRun.holder == holder)
                .values(expires_at=_now() + self.ttl)
                .returning(SessionRun.cancel_requested)
            )
            await db.commit()
        return cancel is not None, bool(cancel)

    async def _release(self, session_id: UUID, holder: str) -> None:
        async with self.sessionmaker() as db:
            await db.execute(
                delete(SessionRun).where(
                    SessionRun.session_id == session_id, SessionRun.holder == holder
                )
            )
            await db.commit()
