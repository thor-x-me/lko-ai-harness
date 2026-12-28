"""Streamed runs that outlive their connection, so a client can reconnect.

A streamed run executes in a background task and appends its events to a buffer,
numbered 1, 2, 3, ... per run. Any number of subscribers read that buffer: a
subscriber replays the events after the one it last saw, then follows live ones.
The SSE response is one subscriber; a client that drops reconnects with
GET /sessions/{id}/events and `Last-Event-ID: <run id>:<seq>` (or `?after=<seq>`).

Disconnecting does not stop a run: cancel it with POST /sessions/{id}/cancel. A
finished run's events stay for RETENTION seconds so a client that dropped near the
end can still read the tail. A buffer keeps at most MAX_EVENTS; a subscriber that
asks for events already dropped gets a `resync` event first, which says to reload
the saved conversation (GET /sessions/{id}/messages) and carry on from there.

In-process: with several workers, a client must reconnect to the worker running the
run (others answer 409). Cancelling works from any worker through the run's lease
(agent/leases.py).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from uuid import UUID

from harness.agent.events import Event, error_event

RETENTION = 300.0  # seconds a finished run's events stay available
MAX_EVENTS = 10_000  # per run; older events are dropped (subscribers get `resync`)


@dataclass(eq=False)
class Run:
    session_id: UUID
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    events: deque[tuple[int, Event]] = field(default_factory=lambda: deque(maxlen=MAX_EVENTS))
    last_seq: int = 0
    finished_at: float | None = None
    task: asyncio.Task | None = None
    source: AsyncIterator[Event] | None = field(default=None, repr=False)
    _changed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def done(self) -> bool:
        return self.finished_at is not None

    def append(self, event: Event) -> None:
        self.last_seq += 1
        self.events.append((self.last_seq, event))
        self._wake()

    def finish(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.monotonic()
            self._wake()

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def event_id(self, seq: int) -> str:
        return f"{self.id}:{seq}"

    async def subscribe(
        self, after: int = 0, heartbeat: float | None = None
    ) -> AsyncIterator[tuple[int, Event] | None]:
        """Events with seq > after, then live ones until the run ends. Yields None
        when `heartbeat` seconds pass with nothing new (time to send a ping)."""
        first = self.events[0][0] if self.events else self.last_seq + 1
        if after < first - 1:
            yield (
                first - 1,
                Event(
                    "resync",
                    {
                        "reason": "events you missed are no longer buffered; reload "
                        "GET /sessions/{id}/messages, then continue from here"
                    },
                ),
            )
            after = first - 1
        while True:
            pending = [(seq, e) for seq, e in self.events if seq > after]
            for seq, event in pending:
                yield seq, event
                after = seq
            if pending:
                continue  # more may have arrived while the caller handled these
            if self.done:
                return
            changed = self._changed  # no await since the check above: nothing missed
            try:
                await asyncio.wait_for(changed.wait(), heartbeat)
            except TimeoutError:
                yield None


class RunManager:
    """The latest streamed run of each session, current or recently finished."""

    def __init__(self, retention: float = RETENTION):
        self.retention = retention
        self._runs: dict[UUID, Run] = {}

    async def start(self, session_id: UUID, events: AsyncIterator[Event]) -> Run:
        """Run `events` in the background. The first event is pulled here, so the
        run's refusals (busy, approval pending, missing key) raise to the caller."""
        self._purge()
        first = await anext(events)
        run = Run(session_id=session_id, source=events)
        run.append(first)
        run.task = asyncio.create_task(self._pump(run, events))
        self._runs[session_id] = run
        return run

    async def _pump(self, run: Run, events: AsyncIterator[Event]) -> None:
        try:
            async for event in events:
                run.append(event)
        except asyncio.CancelledError:
            run.append(error_event("cancelled"))
            raise
        finally:
            await _close(run)

    def get(self, session_id: UUID) -> Run | None:
        self._purge()
        return self._runs.get(session_id)

    async def cancel(self, session_id: UUID) -> bool:
        """Stop the session's running run. False if none is running."""
        run = self._runs.get(session_id)
        if run is None or run.done or run.task is None:
            return False
        run.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await run.task
        if not run.done:
            # Cancelled before the task first ran, so _pump never did: close the
            # stream here, or it would keep the session's run lock for good.
            run.append(error_event("cancelled"))
            await _close(run)
        return True

    async def close(self) -> None:
        """Cancel every running run (server shutdown)."""
        for session_id in list(self._runs):
            await self.cancel(session_id)

    def _purge(self) -> None:
        now = time.monotonic()
        for sid, run in list(self._runs.items()):
            if run.finished_at is not None and now - run.finished_at > self.retention:
                del self._runs[sid]


async def _close(run: Run) -> None:
    """Close the run's event stream (releasing the session's run lock) and mark it done."""
    if run.source is not None:
        with contextlib.suppress(Exception):
            await run.source.aclose()  # type: ignore[attr-defined]
        run.source = None
    run.finish()
