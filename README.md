# lko-ai-harness

A GitHub agent harness: a LangGraph agent loop behind an identity layer and a policy gate,
with pluggable model providers and tools (MCP servers or local Python functions).

```
Web UI / API
      │
  Identity ─────────── SWITCH 1 multi_user
      │
  Agent loop (LangGraph) ⇄ Storage (Postgres)
      │               ⇄ Model layer (OpenAI, Anthropic, Google, OpenAI-compatible)
  Policy gate ──────── SWITCH 2 access_control
      │         ⇄ Human approval (risky tools)
  Tool registry
   ├─ MCP servers (GitHub, …)
   └─ Local tools
```

Stack: Python 3.13, FastAPI, PostgreSQL 18, SQLAlchemy 2 (async) + Alembic, LangGraph.

## Setup

```bash
uv sync                          # install
cp .env.example .env             # then fill in SECRET_KEY, model keys, GITHUB_TOKEN
docker compose up -d --wait db   # Postgres 18 on localhost:5434
uv run alembic upgrade head      # app tables
uv run uvicorn harness.api.app:app --reload   # http://127.0.0.1:8000/docs
```

Generate `SECRET_KEY` with
`uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.

Run the tests with `uv run pytest` (needs the database running).

### Everything in Docker

```bash
cp .env.example .env              # SECRET_KEY, model keys; DATABASE_URL is set by compose
docker compose up -d --build      # http://localhost:8080/app/ (API docs at /docs)
```

This starts Postgres, the API (it applies migrations first) and nginx, which serves the
built web app at `/app/` and passes every other path to the API, so the browser sees one
address. The API's own port isn't published. Set `HARNESS_PUBLIC_URL` (default
`http://localhost:8080`) to the address browsers use, since OAuth and Google redirect
there: Google's redirect URI is then `<HARNESS_PUBLIC_URL>/auth/google/callback`.
`WEB_PORT` changes the published port. `config/` is mounted, so after editing
`config/harness.yaml` run `docker compose restart backend`. Code changes need
`docker compose up -d --build`.

### Web app

The web app is in `frontend/` (React, TypeScript, Vite):

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173/app/, forwards API calls to :8000
npm run build    # frontend/dist, which the API then serves at http://127.0.0.1:8000/app/
npm test         # SSE parser and transcript tests
```

It covers sign-in (password and Google), chats with streamed thinking, text, tool calls
and results, approvals, stopping a run, reconnecting to a run after a reload, and older
history. Settings has your default model, API keys (tested before they're saved), MCP
servers (catalog connections, OAuth, your own servers), skills, and users for admins.
Set `HARNESS_API` to point `npm run dev` at another API address.

## Layout

| Path | Diagram box |
| --- | --- |
| `src/harness/api/app.py` | API |
| `src/harness/identity.py` | Identity + switch 1 |
| `src/harness/agent/graph.py` | Agent loop |
| `src/harness/llm.py` | Model layer (retries, fallback) |
| `src/harness/policy.py` | Policy gate + switch 2 |
| `src/harness/tools/` | Tool registry, MCP loading, local tools |
| `src/harness/storage/models.py`, `migrations/` | Storage |
| `config/harness.yaml` | Switches, providers, MCP servers, approval rules |
| `src/harness/google_login.py`, `api/google_auth.py` | Sign in with Google |
| `frontend/` | Web UI |

## Extending

- **Model provider:** add an entry under `models.providers` (`kind: openai_compatible` plus
  `base_url` covers Qwen, vLLM, Ollama and the like). Pick it with `models.default: <provider>/<model>`.
- **MCP server (catalog):** add an entry under `mcp_servers` (langchain-mcp-adapters connection
  format, plus optional `title`/`description`). Put `${cred:NAME}` where a user's own secret goes
  and each user connects it themselves; without it, the server is shared by everyone. Add
  `auth: oauth` for a server that signs users in with OAuth.
- **Local tool:** write a function decorated with `@local_tool` in `src/harness/tools/local.py`.
- **Schema change:** edit `storage/models.py`, then
  `uv run alembic revision --autogenerate -m "..."` and `uv run alembic upgrade head`.

## How it behaves

- Sign in with Google (`google_login` in `config/harness.yaml`, `multi_user` only). Create
  an OAuth client of type "Web application" in Google Cloud with the redirect URI
  `<PUBLIC_BASE_URL>/auth/google/callback`, and put its id and secret in
  `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`. `GET /auth/providers` says which sign-ins
  are on. `GET /auth/google/start` sends the browser to Google (PKCE, a one-time `state`
  and a `nonce`). The callback checks the ID token: Google's signature, issuer, audience,
  expiry, nonce, and that the email is verified. Then it finds the account by Google's
  stable id, or by an email an admin set (`POST /admin/users {"email": ...}` or
  `PATCH /admin/users/{id}`), which links them. A first sign-in creates an account only
  for a Workspace domain in `allowed_domains` (Google's `hd` claim, not just the address)
  or an address in `allowed_emails`; anyone else is refused. Users created this way have
  no password. The browser is sent back to the web app (`FRONTEND_URL`, by default
  `<PUBLIC_BASE_URL>/app/`) with a one-time code in the URL fragment, which the app
  trades for an API token with `POST /auth/google/exchange` within 60 seconds. The
  token never appears in a URL. The OAuth sign-in page for MCP servers offers Google too.
- Signing in (`POST /auth/login`, and the browser sign-in for OAuth) limits failed attempts
  over `login_limits.window_seconds`: per username and address, per address, and per
  username from anywhere (high, so one client can't lock someone out). Past a limit it
  answers 429 with `Retry-After`, even for the right password. Failures are kept in Postgres,
  so the limits hold across workers. Behind a reverse proxy, run uvicorn with
  `--proxy-headers --forwarded-allow-ips=<proxy>` so the address is the client's, not the
  proxy's.
- Tools are named `server.tool` (`github.create_pull_request`) in policy, approvals and audit.
  Model APIs reject dots, so the model sees `server__tool`.
- With `access_control` on, a user sees only tools covered by their grants, and each call is
  checked again at execution against the grant's argument rules (e.g. `{"repo": ["my-org/*"]}`).
  Admins bypass grants.
- Tools matching `approval.require_for` pause the run (LangGraph `interrupt`). The API returns
  `pending_approval`; resume with `POST /sessions/{id}/approval {"approved": true}`. Several
  risky calls in one turn are asked one at a time. While a session is paused, new messages get
  a 409 that lists what is pending.
- `POST /sessions/{id}/messages` and `/approval` answer when the run finishes or pauses:
  `{reply, pending_approval, model}`. They run like streamed runs underneath, so the run goes
  on if the request drops, and `GET /events` and `POST /cancel` work on it. A failed run is
  `{detail, code, retryable}`, with the `error` event's codes, as 429 (`rate_limited`), 502
  (`provider_auth`, `provider_error`), 503 (`provider_unavailable`), 504 (`timeout`), 422
  (`step_limit`), 409 (`cancelled`) or 500 (`internal`).
- Streaming: `POST /sessions/{id}/messages/stream` and `POST /sessions/{id}/approval/stream`
  take the same bodies and return server-sent events:

  | event | data |
  |---|---|
  | `run_started` | `{session_id}` |
  | `thinking_delta` / `text_delta` | `{text}`, as the model produces it |
  | `tool_call` | `{tool_call_id, tool, args}` (`tool` is `server.tool`) |
  | `tool_result` | `{tool_call_id, tool, status: success\|error, content}` |
  | `approval_required` | `{tool_call_id, tool, args}`; answer at `/approval/stream` |
  | `error` | `{code, message, retryable}`; the run stopped |
  | `done` | `{status: completed\|paused, reply, usage}` |

  Every stream ends with one `done` or `error`. A failed tool is a `tool_result` with status
  `error`, not an `error` event. Refusals (session busy, approval pending) are HTTP 409s before
  the stream starts. `: ping` comments keep idle connections open. Try it with
  `curl -N -X POST localhost:8000/sessions/<id>/messages/stream -H
  'content-type: application/json' -d '{"text": "hi"}'`.
- Streamed runs keep going if the client disconnects. Every event has an SSE `id`
  (`<run id>:<seq>`). Reconnect with `GET /sessions/{id}/events` and `Last-Event-ID: <last id>`
  (a browser `EventSource` sends it by itself) or `?after=<seq>` to get the events you missed,
  then the live ones. If the missed events are no longer buffered, a `resync` event comes first:
  reload `GET /sessions/{id}/messages`, then carry on. A finished run's events stay available
  for 5 minutes; after that you get 204. `POST /sessions/{id}/cancel` stops a streamed run: its
  stream ends with an `error` whose code is `cancelled`, and the session stays usable. Starting
  a new run while one is going is a 409 that points to both.
- Several workers (`uvicorn --workers N`, or several hosts on one database): a session runs
  one run at a time across all of them, through a lease in Postgres (`session_runs`) that its
  run renews every 10 s and that lapses 30 s after a worker dies. `POST /sessions/{id}/cancel`
  works from any worker: on the one running it, 204; on another, 202, and the run stops
  within about 10 s. A streamed run's events are buffered in the worker running it, so
  **route each session to one worker**: at the proxy, pick the upstream by hashing the
  session id in the path (`/sessions/{id}/...`), e.g. nginx `hash $session_id consistent;`.
  Then reconnects always reach the run's worker. A reconnect that lands elsewhere gets a 409.
  The client can still call `GET /sessions/{id}/messages`, which has every finished step,
  because the conversation is saved after each step.
- `GET /sessions/{id}/messages` returns the conversation so far, so a client can rebuild a
  chat after a reload: `{session_id, title, status: idle|running|paused, pending_approval,
  items, before}`. Each item is `{type, data}` in the stream's shapes, whole instead of as
  deltas: `user_message`, `thinking`, `text`, `tool_call`, `tool_result`, and
  `approval_required` at the end when paused.
  It's paged by turn (a user message and everything after it, so a tool call and its result
  are never split), newest first: `?turns=` (default 20, at most 200) sets the page size.
  When older turns exist, `before` is set; send it back as `?before=` for the turns before
  those. `status` and `pending_approval` are on every page; the `approval_required` items
  only on the newest.
- Conversation state is checkpointed in Postgres by `langgraph-checkpoint-postgres`, which
  manages its own `checkpoint*` tables (created on startup, excluded from Alembic).
- MCP servers, per user:
  - `GET /mcp/catalog` lists catalog servers, whether you're connected, and whether that is
    through a shared credential (`uses_shared_credentials`) rather than your own.
  - `PUT /mcp/catalog/{key}/credentials {"values": {"GITHUB_TOKEN": "..."}}` connects one with
    your own credentials. It is tested first, and `DELETE` disconnects it.
  - Without your own, a catalog credential falls back to a shared one an admin set with
    `PUT /admin/credentials/{name} {"value": "..."}` (`GET` lists names, `DELETE` removes).
    With `multi_user` off it then falls back to the environment variable of that name. With
    `multi_user` on the environment is ignored (the server logs which variables), so one
    operator token in `.env` can't make every user act as that account.
  - OAuth servers (`auth: oauth` in the catalog, `"oauth": true` in the listing):
    `POST /mcp/catalog/{key}/oauth` returns an `authorization_url`: a link to this server
    (`/oauth/start/{id}`). Open it in a browser. With `multi_user` on it first asks you to sign
    in there, as the same account that asked, then sends you to the provider to approve. The
    provider sends you back to `GET /oauth/callback`, which only completes in a browser
    signed in as that account. That way nobody can start a flow and get someone else to
    approve it, connecting that person's account to theirs. The browser sign-in is a cookie
    limited to `/oauth` pages, never accepted by the API. The callback stores your tokens
    encrypted and says whether it worked (or redirects to `mcp_oauth.return_url` with
    `?server=&status=connected|error&message=`). After that each run sends your token, refreshed
    when it's close to expiry. Discovery follows the MCP authorization spec (protected
    resource metadata, then the authorization server's metadata with its issuer checked).
    The harness registers itself as a client (dynamic client registration) unless the entry
    names one: `oauth: {client_id, client_secret, scopes}`. Set `PUBLIC_BASE_URL` to the
    address browsers reach this server at, since the callback URL is built from it.
    `DELETE /mcp/catalog/{key}/credentials` disconnects. A token is only sent to the URL it
    was issued for. A server with no usable token is left out of runs, and its error says to
    connect.
  - `POST /mcp/servers {"name", "url", "transport", "headers"}` adds your own remote server. It
    is tested first, and its headers are stored encrypted. Only you see its tools. With
    `"auth": "oauth"` it is saved without testing and the response has an
    `authorization_url`. Reconnect with `POST /mcp/servers/{name}/oauth`. Changing its URL
    drops the token. For your own servers every URL discovery finds (metadata, registration
    and token endpoints) must be public, like the server's own.
  - `GET`/`PATCH`/`DELETE /mcp/servers[/{name}]` manage your servers.
  - Rules for user-added servers live under `custom_mcp_servers`: no stdio, public URLs only by
    default, optional approval for every call, and a per-user limit. "Public only" is checked
    on every connection, against the address it actually connects to, so a name that later
    resolves to an internal address (DNS rebinding) is refused. Proxy variables are ignored
    for these connections.
  - With `access_control` on, only admins and users with `can_add_mcp_servers` may add servers
    or use the ones they added. Admins set it with `PATCH /admin/users/{id}
    {"can_add_mcp_servers": true}`. Revoking it switches off servers the user already added,
    but they can still list and delete them. `GET /me` says whether you may add servers
    (`may_add_mcp_servers`), so a client knows whether to offer it.
- Admin endpoints: `GET /admin/users`, `POST /admin/users`, `PATCH /admin/users/{id}`
  (`is_admin`, `can_add_mcp_servers`), `GET`/`PUT`/`DELETE /admin/credentials[/{name}]` and
  `POST /admin/grants`.
- Skills are `SKILL.md` files: YAML front matter with `name` (lowercase, digits, hyphens) and
  `description` (what it does and when to use it), then markdown instructions.
  - Shared skills live in `skills/<name>/SKILL.md` (the folder name must match `name`) and are
    read at startup. Users add their own with `POST /skills {"content": "<SKILL.md text>"}`,
    e.g. `jq -Rs '{content: .}' SKILL.md | curl -X POST localhost:8000/skills -H
    'content-type: application/json' -d @-`. Only they see them, and they can't reuse a shared
    name.
  - `GET /skills` lists shared and your own. `GET /skills/{name}` returns the file.
    `PUT /skills/{name}` replaces yours, `PATCH {"enabled": false}` turns one off, and
    `DELETE` removes it.
  - Each run lists only names and descriptions in the system prompt. The agent calls the
    builtin `skills.load_skill` tool to read a skill's instructions when a task matches, so
    long skills cost tokens only when used. That tool skips grants, since it reads only your
    own skills, but it's audited and approval patterns apply. Settings are under `skills` in
    `config/harness.yaml`.
- Model choice: admins list the models users may pick as globs in `models.allowed` (e.g.
  `["openrouter/*"]`; the default is always allowed). `GET /models` shows them. A user sets a
  personal default with `PUT /me/model {"model": "..."}` (`null` resets it), and a session
  can override it with `POST /sessions {"model": "..."}` or `PATCH /sessions/{id}`. Each run
  uses the session's choice, then the user's, then the default. A choice that's no longer
  allowed falls back. Responses report the model used (`model` in `/messages` replies and in
  the `run_started` and `done` events).
- Users' own API keys: set `byok: optional` or `byok: required` on a provider in
  `config/harness.yaml`. `GET /me/keys` lists those providers and whether you've added a key.
  `PUT /me/keys/{provider} {"api_key": "...", "model": "<a model of that provider>"}` first
  tests the key with one small call to that model (16 output tokens at most, billed to your
  key and recorded in `usage`). The key is saved, encrypted, only if the call succeeds. If it
  fails you get a 422 with the provider's reason and a `code` (`provider_auth` for a rejected
  key, `timeout`, `rate_limited`, ...), and any key you had stays. Keys are never returned,
  and `DELETE` removes one. Your key is then used for that provider's models. With `required`,
  a run on that provider without your key gets a 422 that names the provider, and the
  fallback model is never used to charge the operator instead. `usage.own_key` records which
  calls ran on a user's key.
- Every tool decision goes to `audit_log`; every model call goes to `usage` (tokens, and cost if
  `models.pricing` lists the model).
