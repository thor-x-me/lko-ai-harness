"""The browser side of connecting an MCP server with OAuth.

POST /mcp/catalog/{key}/oauth (or /mcp/servers/{name}/oauth) returns a launch link,
GET /oauth/start/{id}, not the provider's URL. With multi_user on, the browser that
opens it must be signed in as the user who asked, and the callback only completes in
a browser signed in as that user. Otherwise anyone could start a flow and get someone
else to approve it, connecting that person's account to theirs.

The sign-in is a small form here, since the API's bearer tokens never reach a
browser, or Google when google_login is on (api/google_auth.py sets the same
cookie). The cookie holds a BROWSER_SCOPE token, limited to /oauth and never
accepted as API auth. The form is protected against login CSRF by a double-submit
token: a hostile page can't sign a victim's browser in as the attacker, because it
can neither read nor set the CSRF cookie.

With multi_user off there is one user, so the launch link sends the browser straight
on to the provider and the callback checks nothing.
"""

from __future__ import annotations

import html
import math
import secrets
from urllib.parse import parse_qs, quote, urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from harness.bootstrap import Harness
from harness.config import get_settings
from harness.db import SessionLocal
from harness.identity import BROWSER_SCOPE, issue_token, token_user
from harness.logins import LoginThrottled, client_ip, sign_in
from harness.tools.oauth import OAuthError

router = APIRouter(include_in_schema=False)

SESSION_COOKIE = "harness_browser"
CSRF_COOKIE = "harness_csrf"
COOKIE_PATH = "/oauth"
MAX_FORM_BYTES = 4096


def _harness(request: Request) -> Harness:
    return request.app.state.harness


def _bound(h: Harness) -> bool:
    """Must the browser prove who it is? Only when there is more than one user."""
    return h.mcp.cfg.switches.multi_user


def _secure(h: Harness) -> bool:
    return h.mcp.oauth.base_url.startswith("https://")


async def _browser_user(request: Request) -> UUID | None:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    async with SessionLocal() as db:
        user = await token_user(db, token, BROWSER_SCOPE)
    return user.id if user else None


def _page(title: str, body: str, status: int = 200) -> HTMLResponse:
    """body is HTML the caller already escaped."""
    doc = (
        "<!doctype html><html><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:28rem;margin:4rem auto;padding:0 1rem}"
        "label{display:block;margin:.75rem 0 .25rem}input{width:100%;padding:.4rem}"
        "button{margin-top:1rem;padding:.5rem 1rem}.note{color:#a33}</style></head>"
        f"<body><h1>{html.escape(title)}</h1>{body}</body></html>"
    )
    return HTMLResponse(
        doc,
        status_code=status,
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "form-action 'self'; frame-ancestors 'none'",
        },
    )


def _message(title: str, message: str, status: int) -> HTMLResponse:
    return _page(title, f"<p>{html.escape(message)}</p><p>You can close this window.</p>", status)


def _sign_in(
    h: Harness, pending_id: UUID, server: str, note: str | None, status: int = 200
) -> HTMLResponse:
    csrf = secrets.token_urlsafe(32)
    note_html = f'<p class="note">{html.escape(note)}</p>' if note else ""
    google = ""
    if h.google is not None and h.google.enabled:
        next_path = quote(f"/oauth/start/{pending_id}", safe="")
        google = f'<p><a href="/auth/google/start?next={next_path}">Sign in with Google</a></p>'
    body = (
        f"<p>Sign in to connect <b>{html.escape(server)}</b>. Use the account you asked to "
        f"connect it from.</p>{note_html}"
        '<form method="post">'
        f'<input type="hidden" name="csrf" value="{csrf}">'
        '<label for="u">Username</label>'
        '<input id="u" name="username" autocomplete="username" required>'
        '<label for="p">Password</label>'
        '<input id="p" name="password" type="password" autocomplete="current-password" required>'
        "<button>Sign in and continue</button></form>"
        f"{google}"
    )
    response = _page("Sign in", body, status)
    response.set_cookie(
        CSRF_COOKIE,
        csrf,
        path=COOKIE_PATH,
        httponly=True,
        samesite="strict",
        secure=_secure(h),
        max_age=h.mcp.cfg.mcp_oauth.state_ttl_seconds,
    )
    return response


def _wait(exc: LoginThrottled) -> str:
    minutes = math.ceil(exc.retry_after / 60)
    return f"Try again in {minutes} minute{'s' if minutes != 1 else ''}."


@router.get("/oauth/start/{pending_id}")
async def launch(pending_id: UUID, request: Request, h: Harness = Depends(_harness)) -> Response:
    """Send the browser to the provider, once it is signed in as the right user."""
    try:
        pending, authorization_url = await h.mcp.oauth.pending(pending_id)
    except OAuthError as exc:
        return _message("Could not connect", str(exc), 400)
    if not _bound(h):
        return RedirectResponse(authorization_url, status_code=303)
    user = await _browser_user(request)
    if user == pending.user_id:
        return RedirectResponse(authorization_url, status_code=303)
    note = "This browser is signed in as a different account." if user else None
    return _sign_in(h, pending_id, pending.server, note)


@router.post("/oauth/start/{pending_id}")
async def launch_sign_in(
    pending_id: UUID, request: Request, h: Harness = Depends(_harness)
) -> Response:
    try:
        pending, authorization_url = await h.mcp.oauth.pending(pending_id)
    except OAuthError as exc:
        return _message("Could not connect", str(exc), 400)
    if not _bound(h):
        return RedirectResponse(authorization_url, status_code=303)

    raw = await request.body()
    if len(raw) > MAX_FORM_BYTES:
        return _message("Could not connect", "the form was too large", 413)
    form = {k: v[0] for k, v in parse_qs(raw.decode(errors="replace")).items()}
    expected = request.cookies.get(CSRF_COOKIE, "")
    if not expected or not secrets.compare_digest(expected, form.get("csrf", "")):
        return _sign_in(h, pending_id, pending.server, "The form expired. Sign in again.", 400)

    async with SessionLocal() as db:
        try:
            user = await sign_in(
                db,
                h.mcp.cfg.login_limits,
                form.get("username", ""),
                form.get("password", ""),
                client_ip(request),
            )
        except LoginThrottled as exc:
            response = _sign_in(
                h, pending_id, pending.server, f"Too many failed sign-ins. {_wait(exc)}", 429
            )
            response.headers["Retry-After"] = str(exc.retry_after)
            return response
        if user is None:
            return _sign_in(h, pending_id, pending.server, "Wrong username or password.", 401)
        if user.id != pending.user_id:
            return _message(
                "Could not connect",
                "This link was started by another account. Start again from your own.",
                403,
            )
        token = await issue_token(db, user.id, BROWSER_SCOPE)

    response = RedirectResponse(authorization_url, status_code=303)
    set_browser_cookie(response, h, token)
    return response


def set_browser_cookie(response: Response, h: Harness, token: str) -> None:
    """Sign this browser in for the OAuth pages (a BROWSER_SCOPE token)."""
    response.set_cookie(
        SESSION_COOKIE,
        token,
        path=COOKIE_PATH,
        httponly=True,
        # Lax, not Strict: the provider's redirect back to /oauth/callback is a
        # cross-site top-level navigation, and the cookie must come with it.
        samesite="lax",
        secure=_secure(h),
        max_age=get_settings().session_ttl_hours * 3600,
    )
    response.delete_cookie(CSRF_COOKIE, path=COOKIE_PATH)


@router.get("/oauth/callback")
async def callback(
    request: Request,
    state: str = "",
    code: str = "",
    error: str = "",
    error_description: str = "",
    h: Harness = Depends(_harness),
) -> Response:
    """Where providers send the browser after the user approves (or refuses). The
    one-time `state` says whose flow this is; with multi_user on, the browser must be
    signed in as that user."""
    server = ""
    try:
        if not state:
            raise OAuthError("invalid_state", "the provider sent no state")
        if error:
            pending, _ = await h.mcp.oauth.take_pending(state)
            server = pending.server
            raise OAuthError(
                "access_denied" if error == "access_denied" else "provider_error",
                f"{error}: {error_description}"[:300] if error_description else error[:300],
            )
        if not code:
            raise OAuthError("invalid_request", "the provider sent no code")
        allow = None
        if _bound(h):
            browser_user = await _browser_user(request)
            allow = lambda user_id: user_id == browser_user  # noqa: E731
        done = await h.mcp.oauth.finish(state, code, allow=allow)
        server = done.server
        h.mcp.forget(done.user_id, done.server)
    except OAuthError as exc:
        return _result(h, server, ok=False, message=str(exc))
    return _result(h, server, ok=True, message=f"{server} is connected.")


def _result(h: Harness, server: str, *, ok: bool, message: str) -> Response:
    if return_url := h.mcp.cfg.mcp_oauth.return_url:
        query = {"server": server, "status": "connected" if ok else "error"}
        if not ok:
            query["message"] = message
        sep = "&" if "?" in return_url else "?"
        return RedirectResponse(f"{return_url}{sep}{urlencode(query)}", status_code=303)
    return _message("Connected" if ok else "Could not connect", message, 200 if ok else 400)
