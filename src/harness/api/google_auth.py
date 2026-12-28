"""Sign in with Google: the browser endpoints, and the code exchange for the web app.

GET /auth/google/start sends the browser to Google. The callback signs the browser in
for the OAuth pages (the same cookie the password form sets), then either goes on to
an MCP OAuth launch link (`next`) or back to the web app with a one-time code in the
URL fragment: `<frontend>#login_code=...`, or `#login_error=<code>` when it failed.
The fragment never reaches a server or a Referer header. The web app exchanges the
code once, within LOGIN_CODE_TTL, with POST /auth/google/exchange for an API token.
"""

from __future__ import annotations

from datetime import timedelta
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel

from harness.api.oauth_pages import _message, set_browser_cookie
from harness.api.schemas import TokenOut
from harness.bootstrap import Harness
from harness.config import get_settings
from harness.db import SessionLocal
from harness.google_login import GoogleLogin, GoogleLoginError, safe_next
from harness.identity import (
    API_SCOPE,
    BROWSER_SCOPE,
    LOGIN_CODE_SCOPE,
    issue_token,
    take_token,
)

router = APIRouter()

LOGIN_CODE_TTL = timedelta(seconds=60)


class ProvidersOut(BaseModel):
    multi_user: bool  # off: no sign-in at all, every caller is the admin
    password: bool
    google: bool


class ExchangeIn(BaseModel):
    code: str


def _harness(request: Request) -> Harness:
    return request.app.state.harness


def _google(h: Harness) -> GoogleLogin | None:
    """The Google sign-in if it can be used: on, configured, and multi_user on."""
    if h.google is None or not h.google.enabled or not h.mcp.cfg.switches.multi_user:
        return None
    return h.google


def frontend_url() -> str:
    settings = get_settings()
    return settings.frontend_url or settings.public_base_url.rstrip("/") + "/app/"


def _to_app(fragment: dict[str, str]) -> RedirectResponse:
    response = RedirectResponse(f"{frontend_url()}#{urlencode(fragment)}", status_code=303)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@router.get("/auth/providers", response_model=ProvidersOut)
async def providers(h: Harness = Depends(_harness)) -> ProvidersOut:
    """Which ways to sign in this server offers. Needs no token."""
    return ProvidersOut(
        multi_user=h.mcp.cfg.switches.multi_user,
        password=True,
        google=_google(h) is not None,
    )


@router.get("/auth/google/start", include_in_schema=False)
async def start(next: str = "", h: Harness = Depends(_harness)) -> Response:
    google = _google(h)
    if google is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Google sign-in is not enabled")
    response = RedirectResponse(await google.start(safe_next(next)), status_code=303)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/auth/google/callback", include_in_schema=False)
async def callback(
    state: str = "", code: str = "", error: str = "", h: Harness = Depends(_harness)
) -> Response:
    google = _google(h)
    if google is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Google sign-in is not enabled")
    next_path = ""
    try:
        if not state:
            raise GoogleLoginError("invalid_state", "Google sent no state")
        flow = await google.take_flow(state)  # first, so a refused sign-in still uses it up
        next_path = flow.next
        if error or not code:
            raise GoogleLoginError(
                "access_denied" if error == "access_denied" else "google_refused",
                "you cancelled the sign-in" if error == "access_denied" else "Google sent no code",
            )
        user = await google.finish(flow, code)
        async with SessionLocal() as db:
            browser = await issue_token(db, user.id, BROWSER_SCOPE)
            login_code = (
                None
                if next_path
                else await issue_token(db, user.id, LOGIN_CODE_SCOPE, ttl=LOGIN_CODE_TTL)
            )
    except GoogleLoginError as exc:
        if next_path:
            return _message("Could not sign in", str(exc), 400)
        return _to_app({"login_error": exc.code, "message": str(exc)})

    response = (
        RedirectResponse(next_path, status_code=303)
        if next_path
        else _to_app({"login_code": login_code or ""})
    )
    set_browser_cookie(response, h, browser)
    return response


@router.post("/auth/google/exchange", response_model=TokenOut)
async def exchange(body: ExchangeIn) -> TokenOut:
    """Trade the one-time code from the sign-in redirect for an API token."""
    async with SessionLocal() as db:
        user_id = await take_token(db, body.code, LOGIN_CODE_SCOPE)
        if user_id is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "this sign-in code is invalid or used"
            )
        return TokenOut(access_token=await issue_token(db, user_id, API_SCOPE))
