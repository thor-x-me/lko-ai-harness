"""Typed events a run streams to clients (served as SSE by the API).

Every stream starts with `run_started` and ends with exactly one `done` or `error`:

    run_started       {session_id, model}                    model: the model id this run uses
    thinking_delta    {text}                                 model reasoning, as it arrives
    text_delta        {text}                                 model reply text, as it arrives
    tool_call         {tool_call_id, tool, args}             tool is the canonical `server.tool`
    tool_result       {tool_call_id, tool, status, content}  status: success | error
    approval_required {tool_call_id, tool, args}             answer at /approval or /approval/stream
    error             {code, message, retryable}             the run stopped; see ERROR_CODES
    done              {status, reply, usage, model}          status: completed | paused

Over SSE each event also has an `id: <run id>:<seq>`, and a reconnecting client may
first get `resync {reason}` when events it missed are no longer buffered (see
agent/runs.py).

A tool that fails does not end the run: it is a `tool_result` with status error,
which the model sees and can react to. `error` is for the run itself failing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

ERROR_CODES = {
    "step_limit": "the agent reached its step limit (agent.max_steps) before finishing",
    "cancelled": "the run was cancelled",
    "provider_auth": "the model provider rejected the API key",
    "rate_limited": "the model provider is rate limiting requests",
    "provider_unavailable": "the model provider is unavailable",
    "provider_error": "the model provider refused the request",
    "timeout": "the request timed out",
    "internal": "internal error; see the server log",
}


@dataclass(frozen=True)
class Event:
    type: str
    data: dict[str, Any]

    def sse(self, event_id: str | None = None) -> str:
        head = f"id: {event_id}\n" if event_id else ""
        return f"{head}event: {self.type}\ndata: {json.dumps(self.data, default=str)}\n\n"


def error_event(code: str, detail: str | None = None, *, retryable: bool = False) -> Event:
    message = ERROR_CODES[code] + (f": {detail}" if detail else "")
    return Event("error", {"code": code, "message": message, "retryable": retryable})


def _status_code(exc: BaseException) -> int | None:
    """HTTP status of a provider SDK error (openai, anthropic, httpx), if it has one."""
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    return status if isinstance(status, int) else None


def classify_error(exc: BaseException) -> Event:
    """Turn an exception that ended a run into an `error` event a user can act on."""
    status = _status_code(exc)
    # Provider messages are short and useful ("invalid x-api-key", "context too long").
    detail = str(exc)[:500] or type(exc).__name__
    if status in (401, 403):
        return error_event("provider_auth", detail)
    if status == 429:
        return error_event("rate_limited", detail, retryable=True)
    if status is not None and status >= 500:
        return error_event("provider_unavailable", detail, retryable=True)
    if status is not None and status >= 400:
        return error_event("provider_error", detail)
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return error_event("timeout", retryable=True)
    # Unknown failures may carry internals; log them and keep the message generic.
    log.error("run failed", exc_info=exc)
    return error_event("internal")
