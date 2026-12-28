"""HTTP API. Run with: uv run uvicorn harness.api.app:app --reload"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import (
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from harness.agent import (
    AgentRuntime,
    ApprovalPending,
    MissingApiKey,
    NothingPending,
    SessionBusy,
    StepLimitReached,
    UnknownCursor,
)
from harness.agent.events import ERROR_CODES, classify_error
from harness.agent.runs import Run
from harness.api import google_auth, oauth_pages
from harness.api import schemas as s
from harness.bootstrap import Harness, build_harness
from harness.db import SessionLocal, get_db
from harness.identity import (
    API_SCOPE,
    Identity,
    current_identity,
    ensure_admin,
    issue_token,
    take_token,
)
from harness.keys import credential_name
from harness.llm import provider_of
from harness.logins import LoginThrottled, client_ip, sign_in
from harness.security import encrypt, hash_password
from harness.skills import SkillStore
from harness.storage import (
    AgentSession,
    Credential,
    Grant,
    Usage,
    User,
    UserMcpServer,
    UserSkill,
)
from harness.tools import RegisteredTool
from harness.tools.mcp import custom_connection, fill_credentials
from harness.tools.oauth import OAuthError


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with SessionLocal() as db:
        await ensure_admin(db)
    async with build_harness() as harness:
        app.state.harness = harness
        try:
            yield
        finally:
            await harness.runs.close()


app = FastAPI(title="GitHub Agent Harness", lifespan=lifespan)
MAX_HISTORY_TURNS = 200
app.include_router(oauth_pages.router)
app.include_router(google_auth.router)


@app.exception_handler(SessionBusy)
async def session_busy(_: Request, exc: SessionBusy) -> JSONResponse:
    return JSONResponse(
        {
            "detail": "a run is already in progress for this session; follow it with "
            "GET /sessions/{id}/events or stop it with POST /sessions/{id}/cancel"
        },
        status_code=status.HTTP_409_CONFLICT,
    )


@app.exception_handler(ApprovalPending)
async def approval_pending(_: Request, exc: ApprovalPending) -> JSONResponse:
    return JSONResponse(
        {
            "detail": "this session is waiting for an approval; "
            "answer it at POST /sessions/{id}/approval first",
            "pending_approval": exc.pending,
        },
        status_code=status.HTTP_409_CONFLICT,
    )


@app.exception_handler(MissingApiKey)
async def missing_api_key(_: Request, exc: MissingApiKey) -> JSONResponse:
    return JSONResponse(
        {
            "detail": f"{exc.provider} needs your own API key; add it with "
            f"PUT /me/keys/{exc.provider}, or pick another model",
            "code": "missing_api_key",
            "provider": exc.provider,
        },
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    )


@app.exception_handler(NothingPending)
async def nothing_pending(_: Request, exc: NothingPending) -> JSONResponse:
    return JSONResponse(
        {"detail": "this session is not waiting for an approval"},
        status_code=status.HTTP_409_CONFLICT,
    )


@app.exception_handler(LoginThrottled)
async def login_throttled(_: Request, exc: LoginThrottled) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc), "retry_after": exc.retry_after},
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(exc.retry_after)},
    )


@app.exception_handler(OAuthError)
async def oauth_error(_: Request, exc: OAuthError) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc), "code": exc.code}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT
    )


@app.exception_handler(StepLimitReached)
async def step_limit(_: Request, exc: StepLimitReached) -> JSONResponse:
    return JSONResponse(
        {
            "detail": "the agent reached its step limit (agent.max_steps) before finishing; "
            "send another message to continue"
        },
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    )


def harness(request: Request) -> Harness:
    return request.app.state.harness


def runtime(h: Harness = Depends(harness)) -> AgentRuntime:
    return h.runtime


def require_admin(who: Identity = Depends(current_identity)) -> Identity:
    if not who.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin only")
    return who


async def own_session(
    session_id: UUID,
    who: Identity = Depends(current_identity),
    db: AsyncSession = Depends(get_db),
) -> AgentSession:
    row = await db.get(AgentSession, session_id)
    if row is None or row.user_id != who.user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    # The agent run that follows can take minutes. Hand the connection back to the pool
    # now instead of holding it (in an open transaction) until the response is sent.
    await db.close()
    return row


def _check_model(h: Harness, model: str | None) -> None:
    """Refuse a model id users may not pick (see models.allowed)."""
    if model is not None and (h.models is None or not h.models.allowed(model)):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"model {model!r} is not allowed; see GET /models",
        )


def _session_out(row: AgentSession) -> s.SessionOut:
    return s.SessionOut(id=row.id, title=row.title, model=row.model)


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    await db.execute(text("select 1"))
    return {"status": "ok"}


@app.post("/auth/login", response_model=s.TokenOut)
async def do_login(
    body: s.LoginIn,
    request: Request,
    db: AsyncSession = Depends(get_db),
    h: Harness = Depends(harness),
) -> s.TokenOut:
    """A bearer token. Failed attempts are limited (login_limits): past a limit this
    answers 429 with Retry-After, whether or not the password is right."""
    user = await sign_in(
        db, h.mcp.cfg.login_limits, body.username, body.password, client_ip(request)
    )
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid username or password")
    return s.TokenOut(access_token=await issue_token(db, user.id))


@app.post("/auth/logout", status_code=204)
async def do_logout(authorization: str | None = Header(default=None)) -> Response:
    """Revoke the bearer token this request carries. Always 204, so it says nothing
    about whether the token was valid."""
    if authorization and authorization.lower().startswith("bearer "):
        async with SessionLocal() as db:
            await take_token(db, authorization[7:].strip(), API_SCOPE)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/tools", response_model=list[s.ToolOut])
async def list_tools(
    who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> list[s.ToolOut]:
    grants = await h.gate.grants_for(who.user_id) if h.gate.enforcing else []
    own = h.gate.own_servers_allowed(who.is_admin, who.can_add_mcp_servers)
    tools = await h.mcp.tools_for(who.user_id, own_servers=own)
    visible = h.gate.visible(tools, grants, who.is_admin, own_servers=own)
    return [s.ToolOut(id=t.id, description=t.tool.description) for t in visible]


@app.get("/me", response_model=s.MeOut)
async def me(who: Identity = Depends(current_identity), h: Harness = Depends(harness)) -> s.MeOut:
    return s.MeOut(
        id=who.user_id,
        username=who.username,
        is_admin=who.is_admin,
        may_add_mcp_servers=h.gate.own_servers_allowed(who.is_admin, who.can_add_mcp_servers),
        model=who.model,
        effective_model=h.models.resolve(who.model) if h.models else None,
    )


# --- Your own API keys (providers with byok: optional | required) ------------------


def _key_provider(provider: str, h: Harness) -> str:
    if h.keys is None or not h.keys.accepts(provider):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{provider} does not take your own API key")
    return provider


@app.get("/me/keys", response_model=list[s.ApiKeyOut])
async def list_my_keys(
    who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> list[s.ApiKeyOut]:
    """Providers that take your own API key, and whether you've added one."""
    if h.keys is None:
        return []
    have = await h.keys.keys_for(who.user_id)
    return [
        s.ApiKeyOut(provider=p, byok=h.keys.cfg.providers[p].byok, has_key=p in have)
        for p in h.keys.providers
    ]


@app.put(
    "/me/keys/{provider}",
    response_model=s.ApiKeyCheckOut,
    responses={422: {"model": s.ApiKeyCheckFailed, "description": "the key didn't work"}},
)
async def put_my_key(
    provider: str,
    body: s.ApiKeyIn,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(harness),
) -> s.ApiKeyCheckOut | JSONResponse:
    """Use your own key for this provider. It is tested first with one small call to
    `model` (billed to your key) and saved, encrypted, only if that call succeeds.
    The key is never returned."""
    _key_provider(provider, h)
    if provider_of(body.model) != provider:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"{body.model!r} is not a {provider} model"
        )
    _check_model(h, body.model)
    if h.router is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "models are not configured")

    # A network call of up to KEY_CHECK_TIMEOUT: no DB connection is held through it.
    try:
        reply = await h.router.check_key(body.model, body.api_key)
    except Exception as exc:  # noqa: BLE001 - reported to the user, nothing saved
        failed = classify_error(exc).data
        return JSONResponse(
            s.ApiKeyCheckFailed(
                detail=f"the key didn't work with {body.model}: {failed['message']}",
                code=failed["code"],
                retryable=failed["retryable"],
            ).model_dump(),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    usage = reply.usage_metadata or {}
    tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    async with SessionLocal() as db:
        await _upsert_credential(db, who.user_id, credential_name(provider), body.api_key)
        db.add(
            Usage(
                user_id=who.user_id,
                model=body.model,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                own_key=True,
                cost_usd=h.router.cost(body.model, tokens_in, tokens_out),
            )
        )
        await db.commit()
    return s.ApiKeyCheckOut(
        provider=provider, model=body.model, input_tokens=tokens_in, output_tokens=tokens_out
    )


@app.delete("/me/keys/{provider}", status_code=204)
async def delete_my_key(
    provider: str,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(harness),
    db: AsyncSession = Depends(get_db),
) -> None:
    _key_provider(provider, h)
    await db.execute(
        delete(Credential).where(
            Credential.user_id == who.user_id, Credential.name == credential_name(provider)
        )
    )
    await db.commit()


@app.get("/models", response_model=s.ModelsOut)
async def list_models(
    _: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> s.ModelsOut:
    """The models you may pick for yourself (PUT /me/model) or a session."""
    if h.models is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "model choice is not configured")
    return s.ModelsOut(default=h.models.default, allowed=h.models.cfg.allowed)


@app.put("/me/model", response_model=s.MeOut)
async def set_my_model(
    body: s.ModelPrefIn,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(harness),
    db: AsyncSession = Depends(get_db),
) -> s.MeOut:
    """Your default model for sessions that don't pick one. null = the configured default."""
    _check_model(h, body.model)
    user = await db.get(User, who.user_id)
    user.model = body.model
    await db.commit()
    return await me(replace(who, model=body.model), h)


@app.post("/sessions", response_model=s.SessionOut, status_code=201)
async def create_session(
    body: s.SessionIn,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(harness),
    db: AsyncSession = Depends(get_db),
) -> s.SessionOut:
    _check_model(h, body.model)
    row = AgentSession(user_id=who.user_id, title=body.title, model=body.model)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return _session_out(row)


@app.get("/sessions", response_model=list[s.SessionOut])
async def list_sessions(
    who: Identity = Depends(current_identity), db: AsyncSession = Depends(get_db)
) -> list[s.SessionOut]:
    rows = await db.scalars(
        select(AgentSession)
        .where(AgentSession.user_id == who.user_id)
        .order_by(AgentSession.id.desc())
    )
    return [_session_out(r) for r in rows]


@app.patch("/sessions/{session_id}", response_model=s.SessionOut)
async def update_session(
    body: s.SessionPatch,
    session: AgentSession = Depends(own_session),
    h: Harness = Depends(harness),
) -> s.SessionOut:
    """Rename a session or change its model. A new model applies from the next message;
    the conversation so far is kept."""
    changes = body.model_dump(include=body.model_fields_set)
    if "model" in changes:
        _check_model(h, changes["model"])
    async with SessionLocal() as db:  # own_session gave its connection back
        row = await db.get(AgentSession, session.id)
        for key, value in changes.items():
            setattr(row, key, value)
        await db.commit()
        return _session_out(row)


@app.get("/sessions/{session_id}/messages", response_model=s.HistoryOut)
async def session_history(
    turns: int = Query(default=20, ge=1, le=MAX_HISTORY_TURNS),
    before: str | None = None,
    session: AgentSession = Depends(own_session),
    rt: AgentRuntime = Depends(runtime),
) -> s.HistoryOut:
    """The conversation in the stream's event shapes (whole, not deltas), so a client
    can rebuild the chat after a reload. Paged by turn (a user message and what
    followed it), newest first: the response's `before`, sent back as `?before=`,
    gets the turns before those. `status` says whether a run is going (`running`) or
    waiting on `pending_approval` (`paused`); both are on every page."""
    try:
        page = await rt.history(session.id, turns=turns, before=before)
    except UnknownCursor as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "before is not a turn in this session"
        ) from exc
    return s.HistoryOut(
        session_id=session.id,
        title=session.title,
        status=page.status,
        pending_approval=page.pending,
        items=[s.EventOut(type=e.type, data=e.data) for e in page.items],
        before=page.before,
    )


@app.post("/sessions/{session_id}/messages", response_model=s.RunOut)
async def send_message(
    body: s.MessageIn,
    session: AgentSession = Depends(own_session),
    who: Identity = Depends(current_identity),
    rt: AgentRuntime = Depends(runtime),
    h: Harness = Depends(harness),
) -> s.RunOut:
    """Run the agent and answer when it finishes or pauses. The run goes in the
    background like a streamed one, so GET /events and POST /cancel work on it, and it
    keeps going if this request is dropped. A failed run is an error with
    `{detail, code, retryable}` (codes as for the `error` event)."""
    events = rt.stream(who, session.id, body.text, model=session.model)
    return await _wait(await h.runs.start(session.id, events))


@app.post("/sessions/{session_id}/approval", response_model=s.RunOut)
async def approve(
    body: s.ApprovalIn,
    session: AgentSession = Depends(own_session),
    who: Identity = Depends(current_identity),
    rt: AgentRuntime = Depends(runtime),
    h: Harness = Depends(harness),
) -> s.RunOut:
    """Answer the approval the session is paused on, then like POST /messages."""
    events = rt.stream_resume(who, session.id, body.approved, model=session.model)
    return await _wait(await h.runs.start(session.id, events))


# HTTP status for a failed run, by `error` event code.
RUN_ERROR_STATUS = {
    "step_limit": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "cancelled": status.HTTP_409_CONFLICT,
    "provider_auth": status.HTTP_502_BAD_GATEWAY,
    "rate_limited": status.HTTP_429_TOO_MANY_REQUESTS,
    "provider_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    "provider_error": status.HTTP_502_BAD_GATEWAY,
    "timeout": status.HTTP_504_GATEWAY_TIMEOUT,
}


class RunFailed(Exception):
    def __init__(self, error: dict[str, Any]):
        super().__init__(error.get("message", ""))
        self.error = error


@app.exception_handler(RunFailed)
async def run_failed(_: Request, exc: RunFailed) -> JSONResponse:
    code = exc.error.get("code", "internal")
    return JSONResponse(
        {"detail": exc.error.get("message"), "code": code, "retryable": exc.error.get("retryable")},
        status_code=RUN_ERROR_STATUS.get(code, status.HTTP_500_INTERNAL_SERVER_ERROR),
    )


async def _wait(run: Run) -> s.RunOut:
    """Follow a run to its end: its result, or RunFailed."""
    pending: list[dict[str, Any]] = []
    async for item in run.subscribe():
        if item is None:
            continue
        _, event = item
        if event.type == "approval_required":
            pending.append(event.data)
        elif event.type == "error":
            raise RunFailed(event.data)
        elif event.type == "done":
            return s.RunOut(
                reply=event.data["reply"], pending_approval=pending, model=event.data["model"]
            )
    raise RunFailed({"code": "internal", "message": ERROR_CODES["internal"]})


# --- Streaming -----------------------------------------------------------------
# Server-sent events; the event types are documented in harness/agent/events.py.
# A streamed run executes in the background (agent/runs.py): the response follows
# it, disconnecting doesn't stop it, and GET /events reconnects to it.

HEARTBEAT_SECONDS = 15.0


def _follow(run: Run, after: int = 0) -> StreamingResponse:
    """An SSE response that follows `run` from the event after `after`."""

    async def body() -> AsyncIterator[str]:
        # Heartbeats keep proxies from dropping the connection while a tool runs.
        async for item in run.subscribe(after, heartbeat=HEARTBEAT_SECONDS):
            if item is None:
                yield ": ping\n\n"
            else:
                seq, event = item
                yield event.sse(run.event_id(seq))

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/sessions/{session_id}/messages/stream", response_class=StreamingResponse)
async def send_message_stream(
    body: s.MessageIn,
    session: AgentSession = Depends(own_session),
    who: Identity = Depends(current_identity),
    rt: AgentRuntime = Depends(runtime),
    h: Harness = Depends(harness),
) -> StreamingResponse:
    """Like POST /messages, as server-sent events: text and thinking deltas, tool
    calls and results, approval requests, then `done` or `error`. Refusals (busy,
    approval pending, missing API key) are HTTP errors before the stream starts."""
    events = rt.stream(who, session.id, body.text, model=session.model)
    return _follow(await h.runs.start(session.id, events))


@app.post("/sessions/{session_id}/approval/stream", response_class=StreamingResponse)
async def approve_stream(
    body: s.ApprovalIn,
    session: AgentSession = Depends(own_session),
    who: Identity = Depends(current_identity),
    rt: AgentRuntime = Depends(runtime),
    h: Harness = Depends(harness),
) -> StreamingResponse:
    """Like POST /approval, as server-sent events."""
    events = rt.stream_resume(who, session.id, body.approved, model=session.model)
    return _follow(await h.runs.start(session.id, events))


@app.get(
    "/sessions/{session_id}/events",
    response_class=StreamingResponse,
    responses={204: {"description": "no streamed run to reconnect to"}},
)
async def reconnect(
    session: AgentSession = Depends(own_session),
    h: Harness = Depends(harness),
    last_event_id: str | None = Header(default=None),
    after: int | None = None,
) -> Response:
    """Reconnect to the session's streamed run: the events you missed, then live ones
    until it ends. Send the last `id` you received as `Last-Event-ID` (EventSource does
    this by itself), or `?after=<seq>` for the current run. An id from an earlier run
    replays the current one from its start. 204 when there is no run to follow: it
    finished more than a few minutes ago (use GET /messages) or was never streamed."""
    run = h.runs.get(session.id)
    if run is None:
        if h.runtime is not None and await h.runtime.is_running(session.id):
            # Event buffers live in the worker running the run.
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "the run is on another worker; follow its saved steps with "
                "GET /sessions/{id}/messages, or route this session to one worker",
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    if after is None:
        run_id, _, seq = (last_event_id or "").partition(":")
        after = int(seq) if run_id == run.id and seq.isdigit() else 0
    return _follow(run, after)


@app.post("/sessions/{session_id}/cancel", status_code=204)
async def cancel_run(
    session: AgentSession = Depends(own_session), h: Harness = Depends(harness)
) -> Response:
    """Stop the session's streamed run. Its stream ends with `error` code `cancelled`;
    tool calls it had started get an error result, and the session stays usable.
    204: stopped. 202: the run is on another worker, which stops it within seconds."""
    if await h.runs.cancel(session.id):
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    leases = h.runtime.leases if h.runtime else None
    if leases is not None and await leases.request_cancel(session.id):
        return Response(status_code=status.HTTP_202_ACCEPTED)
    raise HTTPException(status.HTTP_409_CONFLICT, "no streamed run is in progress")


@app.put("/credentials", status_code=204)
async def put_credential(
    body: s.CredentialIn,
    who: Identity = Depends(current_identity),
    db: AsyncSession = Depends(get_db),
) -> None:
    await _upsert_credential(db, who.user_id, body.name, body.value)
    await db.commit()


async def _upsert_credential(db: AsyncSession, user_id: UUID | None, name: str, value: str) -> None:
    stmt = insert(Credential).values(user_id=user_id, name=name, ciphertext=encrypt(value))
    stmt = stmt.on_conflict_do_update(
        constraint="uq_credentials_user_id", set_={"ciphertext": stmt.excluded.ciphertext}
    )
    await db.execute(stmt)


# --- MCP servers -------------------------------------------------------------
# These endpoints connect to remote servers, which can take seconds, so they open
# short DB sessions around the network call instead of holding one through it.


async def _probe(
    h: Harness, name: str, connection: dict[str, Any], *, user_added: bool
) -> list[RegisteredTool]:
    try:
        return await h.mcp.probe(name, connection, user_added=user_added)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        detail = f"could not list tools from {name}: {exc or type(exc).__name__}"
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail) from exc


def _tools_out(server: str, tools: list[RegisteredTool]) -> s.McpToolsOut:
    return s.McpToolsOut(server=server, tools=[t.id for t in tools])


@app.get("/mcp/catalog", response_model=list[s.McpCatalogOut])
async def mcp_catalog(
    who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> list[s.McpCatalogOut]:
    names = {n for e in h.mcp.catalog.values() for n in e.credentials}
    async with SessionLocal() as db:
        have = await h.mcp.resolve_credentials(db, who.user_id, names)
    tokens = await h.mcp.oauth.connected(who.user_id)
    return [
        s.McpCatalogOut(
            key=e.key,
            title=e.title,
            description=e.description,
            credentials=list(e.credentials),
            connected=all(n in have for n in e.credentials)
            and (not e.uses_oauth or tokens.get(e.key) == e.connection.get("url")),
            oauth=e.uses_oauth,
            uses_shared_credentials=any(
                have.get(n, ("", "own"))[1] != "own" for n in e.credentials
            ),
        )
        for e in h.mcp.catalog.values()
    ]


@app.put("/mcp/catalog/{key}/credentials", response_model=s.McpToolsOut)
async def connect_catalog_server(
    key: str,
    body: s.McpCredentialsIn,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(harness),
) -> s.McpToolsOut:
    """Connect a per-user catalog server with your own credentials (tested before saving)."""
    entry = h.mcp.catalog.get(key)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such catalog server")
    if not entry.credentials:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{key} takes no credentials")
    if unknown := set(body.values) - set(entry.credentials):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"{key} does not use {sorted(unknown)}"
        )
    async with SessionLocal() as db:
        creds = {**await h.mcp.credentials(db, who.user_id, entry.credentials), **body.values}
    if missing := [n for n in entry.credentials if n not in creds]:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"missing {missing}")
    connection = fill_credentials(entry.connection, creds)
    if entry.uses_oauth:
        authorized = await h.mcp.authorize(who.user_id, key, connection, False)
        if authorized is None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"{key} also needs OAuth access; connect with POST /mcp/catalog/{key}/oauth "
                "first, then add these credentials",
            )
        connection = authorized
    tools = await _probe(h, key, connection, user_added=False)
    async with SessionLocal() as db:
        for name, value in body.values.items():
            await _upsert_credential(db, who.user_id, name, value)
        await db.commit()
    h.mcp.forget(who.user_id, key)
    return _tools_out(key, tools)


@app.delete("/mcp/catalog/{key}/credentials", status_code=204)
async def disconnect_catalog_server(
    key: str, who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> None:
    """Disconnect: remove your credentials and OAuth tokens for this server. Credentials
    are by name, so another catalog server that uses the same name loses them too."""
    entry = h.mcp.catalog.get(key)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such catalog server")
    async with SessionLocal() as db:
        await db.execute(
            delete(Credential).where(
                Credential.user_id == who.user_id, Credential.name.in_(entry.credentials)
            )
        )
        await h.mcp.oauth.disconnect(db, who.user_id, key)
        await db.commit()
    h.mcp.forget(who.user_id, key)


@app.post("/mcp/catalog/{key}/oauth", response_model=s.McpOAuthStartOut)
async def oauth_catalog_server(
    key: str, who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> s.McpOAuthStartOut:
    """Start connecting a catalog server that uses OAuth. Open the returned URL in a
    browser (api/oauth_pages.py): with multi_user on it asks you to sign in there, then
    sends you to the provider to approve, and back to GET /oauth/callback."""
    entry = h.mcp.catalog.get(key)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such catalog server")
    if not entry.uses_oauth:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{key} does not use OAuth")
    started = await h.mcp.oauth.start(
        who.user_id, key, entry.connection["url"], preset=entry.oauth_client
    )
    return s.McpOAuthStartOut(server=key, authorization_url=started.launch_url)


def _may_add_servers(
    who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> Harness:
    """For adding and changing your own servers. Listing and deleting stay open, so a
    user who loses the permission can still see and remove what they added."""
    if not h.mcp.cfg.custom_mcp_servers.enabled:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "custom MCP servers are turned off")
    if not h.gate.own_servers_allowed(who.is_admin, who.can_add_mcp_servers):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "you may not add MCP servers; ask an admin for access"
        )
    return h


def _server_out(h: Harness, row: UserMcpServer, tokens: dict[str, str]) -> s.UserMcpServerOut:
    """tokens: McpOAuth.connected for the row's owner."""
    headers = custom_connection(row).get("headers") or {}
    return s.UserMcpServerOut(
        name=row.name,
        transport=row.transport,
        url=row.url,
        header_names=sorted(headers),
        auth=row.auth,
        oauth_connected=tokens.get(row.name) == row.url if row.auth == "oauth" else None,
        enabled=row.enabled,
        last_error=h.mcp.last_error(row.user_id, row.name),
    )


async def _own_server(db: AsyncSession, who: Identity, name: str) -> UserMcpServer:
    row = await db.scalar(
        select(UserMcpServer).where(
            UserMcpServer.user_id == who.user_id, UserMcpServer.name == name
        )
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such MCP server")
    return row


def _encrypt_headers(headers: dict[str, str] | None) -> bytes | None:
    return encrypt(json.dumps(headers)) if headers else None


@app.get("/mcp/servers", response_model=list[s.UserMcpServerOut])
async def list_mcp_servers(
    who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> list[s.UserMcpServerOut]:
    tokens = await h.mcp.oauth.connected(who.user_id)
    async with SessionLocal() as db:
        rows = await db.scalars(
            select(UserMcpServer)
            .where(UserMcpServer.user_id == who.user_id)
            .order_by(UserMcpServer.name)
        )
        return [_server_out(h, r, tokens) for r in rows]


@app.post("/mcp/servers", response_model=s.McpToolsOut, status_code=201)
async def add_mcp_server(
    body: s.UserMcpServerIn,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(_may_add_servers),
) -> s.McpToolsOut:
    """Add an MCP server for yourself. With headers, it is connected and its tools listed
    before saving. With OAuth, it is saved first and the response has the URL where you
    approve access; its tools show up on the first run after that."""
    rules = h.mcp.cfg.custom_mcp_servers
    if h.mcp.reserved(body.name):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{body.name} is a reserved server name")
    if body.transport not in rules.transports:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"transport {body.transport} is not allowed"
        )
    async with SessionLocal() as db:
        count = await db.scalar(
            select(func.count())
            .select_from(UserMcpServer)
            .where(UserMcpServer.user_id == who.user_id)
        )
    if (count or 0) >= rules.max_per_user:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"limit of {rules.max_per_user} servers")

    connection: dict[str, Any] = {"transport": body.transport, "url": body.url}
    if body.headers:
        connection["headers"] = body.headers
    tools: list[RegisteredTool] = []
    if body.auth == "oauth":
        try:
            await h.mcp.check_user_url(body.url)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    else:
        tools = await _probe(h, body.name, connection, user_added=True)

    async with SessionLocal() as db:
        db.add(
            UserMcpServer(
                user_id=who.user_id,
                name=body.name,
                transport=body.transport,
                url=body.url,
                headers_ciphertext=_encrypt_headers(body.headers),
                auth=body.auth,
            )
        )
        try:
            await db.commit()
        except IntegrityError as exc:
            raise HTTPException(
                status.HTTP_409_CONFLICT, f"you already have a server named {body.name}"
            ) from exc
    h.mcp.forget(who.user_id, body.name)
    out = _tools_out(body.name, tools)
    if body.auth == "oauth":
        # Saved already, so a failure here leaves a server to retry with
        # POST /mcp/servers/{name}/oauth; the error says what went wrong.
        started = await h.mcp.oauth.start(who.user_id, body.name, body.url, check=True)
        out.authorization_url = started.launch_url
    return out


@app.post("/mcp/servers/{name}/oauth", response_model=s.McpOAuthStartOut)
async def oauth_mcp_server(
    name: str, who: Identity = Depends(current_identity), h: Harness = Depends(_may_add_servers)
) -> s.McpOAuthStartOut:
    """(Re)connect one of your servers that uses OAuth: returns the URL to approve at."""
    async with SessionLocal() as db:
        row = await _own_server(db, who, name)
    if row.auth != "oauth":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{name} does not use OAuth")
    started = await h.mcp.oauth.start(who.user_id, name, row.url, check=True)
    return s.McpOAuthStartOut(server=name, authorization_url=started.launch_url)


@app.patch("/mcp/servers/{name}", response_model=s.UserMcpServerOut)
async def update_mcp_server(
    name: str,
    body: s.UserMcpServerPatch,
    who: Identity = Depends(current_identity),
    h: Harness = Depends(_may_add_servers),
) -> s.UserMcpServerOut:
    async with SessionLocal() as db:
        row = await _own_server(db, who, name)
        connection = custom_connection(row)
        was_enabled = row.enabled
        uses_oauth = row.auth == "oauth"
    if body.url is not None:
        connection["url"] = body.url
    if body.headers is not None:
        connection["headers"] = body.headers
    enabled = was_enabled if body.enabled is None else body.enabled
    changed = body.url is not None or body.headers is not None or (enabled and not was_enabled)
    if uses_oauth and body.url is not None:
        # The token is for the old URL: never send it elsewhere. Connect again after.
        try:
            await h.mcp.check_user_url(body.url)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    elif enabled and changed:
        if uses_oauth:
            authorized = await h.mcp.authorize(who.user_id, name, connection, True)
            if authorized is not None:
                await _probe(h, name, authorized, user_added=True)
        else:
            await _probe(h, name, connection, user_added=True)

    async with SessionLocal() as db:
        row = await _own_server(db, who, name)
        if uses_oauth and body.url is not None and body.url != row.url:
            await h.mcp.oauth.disconnect(db, who.user_id, name)
        row.url = connection["url"]
        row.headers_ciphertext = _encrypt_headers(connection.get("headers"))
        row.enabled = enabled
        await db.commit()
    h.mcp.forget(who.user_id, name)
    return _server_out(h, row, await h.mcp.oauth.connected(who.user_id))


@app.delete("/mcp/servers/{name}", status_code=204)
async def delete_mcp_server(
    name: str, who: Identity = Depends(current_identity), h: Harness = Depends(harness)
) -> None:
    async with SessionLocal() as db:
        await db.delete(await _own_server(db, who, name))
        await h.mcp.oauth.disconnect(db, who.user_id, name)
        await db.commit()
    h.mcp.forget(who.user_id, name)


def _user_out(user: User) -> s.UserOut:
    return s.UserOut(
        id=user.id,
        username=user.username,
        is_admin=user.is_admin,
        can_add_mcp_servers=user.can_add_mcp_servers,
        email=user.email,
        google_linked=user.google_sub is not None,
    )


@app.get("/admin/users", response_model=list[s.UserOut], dependencies=[Depends(require_admin)])
async def list_users(db: AsyncSession = Depends(get_db)) -> list[s.UserOut]:
    return [_user_out(u) for u in await db.scalars(select(User).order_by(User.username))]


# --- Skills ------------------------------------------------------------------------
# Shared skills come from the skills directory; users add their own here.


def _skills(h: Harness = Depends(harness)) -> SkillStore:
    if h.skills is None or not h.skills.cfg.enabled:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "skills are turned off")
    return h.skills


def _own_skills(store: SkillStore = Depends(_skills)) -> SkillStore:
    if not store.cfg.user_skills:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "adding your own skills is turned off")
    return store


def _parse(store: SkillStore, content: str):
    try:
        return store.parse(content)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


async def _own_skill(db: AsyncSession, who: Identity, name: str) -> UserSkill:
    row = await db.scalar(
        select(UserSkill).where(UserSkill.user_id == who.user_id, UserSkill.name == name)
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such skill of yours")
    return row


def _skill_out(row: UserSkill) -> s.SkillOut:
    return s.SkillOut(name=row.name, description=row.description, source="own", enabled=row.enabled)


@app.get("/skills", response_model=list[s.SkillOut])
async def list_skills(
    who: Identity = Depends(current_identity),
    store: SkillStore = Depends(_skills),
    db: AsyncSession = Depends(get_db),
) -> list[s.SkillOut]:
    """Shared skills, then yours (including disabled ones)."""
    shared = [
        s.SkillOut(name=k.name, description=k.description, source="shared", enabled=True)
        for k in store.shared.values()
    ]
    rows = await db.scalars(
        select(UserSkill).where(UserSkill.user_id == who.user_id).order_by(UserSkill.name)
    )
    return shared + [_skill_out(r) for r in rows]


@app.get("/skills/{name}", response_model=s.SkillDetailOut)
async def get_skill(
    name: str,
    who: Identity = Depends(current_identity),
    store: SkillStore = Depends(_skills),
    db: AsyncSession = Depends(get_db),
) -> s.SkillDetailOut:
    if shared := store.shared.get(name):
        return s.SkillDetailOut(
            name=shared.name,
            description=shared.description,
            source="shared",
            enabled=True,
            content=shared.content,
        )
    row = await _own_skill(db, who, name)
    return s.SkillDetailOut(**_skill_out(row).model_dump(), content=row.content)


@app.post("/skills", response_model=s.SkillOut, status_code=201)
async def add_skill(
    body: s.SkillIn,
    who: Identity = Depends(current_identity),
    store: SkillStore = Depends(_own_skills),
    db: AsyncSession = Depends(get_db),
) -> s.SkillOut:
    """Add a skill for yourself from the text of its SKILL.md."""
    skill = _parse(store, body.content)
    if skill.name in store.shared:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{skill.name} is a shared skill")
    count = await db.scalar(
        select(func.count()).select_from(UserSkill).where(UserSkill.user_id == who.user_id)
    )
    if (count or 0) >= store.cfg.max_per_user:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"limit of {store.cfg.max_per_user} skills")
    row = UserSkill(
        user_id=who.user_id,
        name=skill.name,
        description=skill.description,
        content=body.content,
    )
    db.add(row)
    try:
        await db.commit()
    except IntegrityError as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"you already have a skill named {skill.name}"
        ) from exc
    return _skill_out(row)


@app.put("/skills/{name}", response_model=s.SkillOut)
async def replace_skill(
    name: str,
    body: s.SkillIn,
    who: Identity = Depends(current_identity),
    store: SkillStore = Depends(_own_skills),
    db: AsyncSession = Depends(get_db),
) -> s.SkillOut:
    """Replace one of your skills. The name in its front matter must stay the same."""
    skill = _parse(store, body.content)
    if skill.name != name:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"front matter name {skill.name!r} doesn't match {name!r}",
        )
    row = await _own_skill(db, who, name)
    row.description, row.content = skill.description, body.content
    await db.commit()
    return _skill_out(row)


@app.patch("/skills/{name}", response_model=s.SkillOut)
async def update_skill(
    name: str,
    body: s.SkillPatch,
    who: Identity = Depends(current_identity),
    db: AsyncSession = Depends(get_db),
    _store: SkillStore = Depends(_skills),
) -> s.SkillOut:
    row = await _own_skill(db, who, name)
    row.enabled = body.enabled
    await db.commit()
    return _skill_out(row)


@app.delete("/skills/{name}", status_code=204)
async def delete_skill(
    name: str,
    who: Identity = Depends(current_identity),
    db: AsyncSession = Depends(get_db),
    _store: SkillStore = Depends(_skills),
) -> None:
    await db.delete(await _own_skill(db, who, name))
    await db.commit()


@app.post("/admin/users", status_code=201, dependencies=[Depends(require_admin)])
async def create_user(body: s.UserIn, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    if not body.password and not body.email:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "give a password, or an email for signing in with Google",
        )
    user = User(
        username=body.username,
        password_hash=hash_password(body.password) if body.password else None,
        email=body.email.lower() if body.email else None,
        is_admin=body.is_admin,
        can_add_mcp_servers=body.can_add_mcp_servers,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{body.username} or that email already exists"
        ) from exc
    return {"id": str(user.id)}


@app.patch("/admin/users/{user_id}", response_model=s.UserOut)
async def update_user(
    user_id: UUID,
    body: s.UserPatch,
    who: Identity = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> s.UserOut:
    """Change a user's admin flag, MCP-server permission or Google sign-in email. Takes
    effect on their next request: revoking `can_add_mcp_servers` also switches off
    servers they added."""
    user = await db.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such user")
    if body.is_admin is False and user.id == who.user_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "you cannot remove your own admin role")
    if body.is_admin is not None:
        user.is_admin = body.is_admin
    if body.can_add_mcp_servers is not None:
        user.can_add_mcp_servers = body.can_add_mcp_servers
    if body.email is not None:
        if body.email.lower() != (user.email or ""):
            user.google_sub = None  # a new address must be linked again
        user.email = body.email.lower() or None
    try:
        await db.commit()
    except IntegrityError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "another user has that email") from exc
    return _user_out(user)


# Shared credentials (user_id NULL): every user without their own credential of that
# name uses this one, so their calls act as this account. With multi_user on this is
# the only way to share one; the environment fallback is single-user only.


@app.get("/admin/credentials", response_model=list[str], dependencies=[Depends(require_admin)])
async def list_shared_credentials(db: AsyncSession = Depends(get_db)) -> list[str]:
    """Names of shared credentials (values are never returned)."""
    rows = await db.scalars(
        select(Credential.name).where(Credential.user_id.is_(None)).order_by(Credential.name)
    )
    return list(rows)


@app.put("/admin/credentials/{name}", status_code=204, dependencies=[Depends(require_admin)])
async def put_shared_credential(
    name: str, body: s.SharedCredentialIn, db: AsyncSession = Depends(get_db)
) -> None:
    await _upsert_credential(db, None, name, body.value)
    await db.commit()


@app.delete("/admin/credentials/{name}", status_code=204, dependencies=[Depends(require_admin)])
async def delete_shared_credential(name: str, db: AsyncSession = Depends(get_db)) -> None:
    result = await db.execute(
        delete(Credential).where(Credential.user_id.is_(None), Credential.name == name)
    )
    if not result.rowcount:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such shared credential")
    await db.commit()


@app.post("/admin/grants", status_code=201, dependencies=[Depends(require_admin)])
async def create_grant(body: s.GrantIn, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    grant = Grant(**body.model_dump())
    db.add(grant)
    await db.commit()
    return {"id": str(grant.id)}


# --- Web app -------------------------------------------------------------------
# The build of frontend/ (npm run build), when there is one. In development, run
# `npm run dev` in frontend/ instead: it serves the app on :5173 and proxies the API.

FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"

if FRONTEND_DIST.is_dir():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIST, html=True), name="app")
