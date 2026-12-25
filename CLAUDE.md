# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A GitHub agent harness: a LangGraph agent loop that sits behind an identity layer and a policy gate, with pluggable model providers and tools (MCP servers or local Python functions). The target design is `github-harness-architecture.excalidraw`; keep code changes consistent with it.

Stack: Python 3.13 (uv), FastAPI, PostgreSQL 18, SQLAlchemy 2 async + Alembic, LangGraph.

## Commands

```bash
uv sync                                   # install deps
docker compose up -d --wait               # Postgres 18 on localhost:5434 (not 5432/5433)
uv run alembic upgrade head               # apply migrations
uv run alembic revision --autogenerate -m "msg"   # after editing storage/models.py
uv run uvicorn harness.api.app:app --reload   # API at http://127.0.0.1:8000/docs
uv run pytest                             # all tests (Postgres must be running)
uv run pytest tests/test_agent.py::test_risky_tool_pauses_for_approval_then_runs
uv run ruff format . && uv run ruff check . --fix
```

Settings come from `.env` (see `.env.example`); harness behaviour comes from `config/harness.yaml`, where `${VAR}` is expanded from the environment.

## Architecture

The request path is: API → `identity.current_identity` → `AgentRuntime` (`agent/runtime.py`) → compiled graph (`agent/graph.py`) → model (`llm.ModelRouter`) and tools (`ToolNode` wrapped by the policy gate). `bootstrap.build_harness()` wires all of it for the API lifespan. Change wiring there.

**Two switches** (`config/harness.yaml` → `switches`):
- `multi_user` (`identity.py`). Off: every caller resolves to the built-in admin from `ADMIN_USERNAME`, created on demand. On: callers send a bearer token from `POST /auth/login`, and only its SHA-256 is stored in `auth_tokens`.
- `access_control` (`policy.py`). Off: everything allowed. On: denied unless the user has a `Grant` (server → tool glob → `arg_rules` globs). Admins bypass grants. Approval rules (`approval.require_for`) apply whatever the switch says.

**The policy gate runs twice, on purpose.** The `agent` node binds only `gate.visible(...)` tools (server/tool level). The `guarded` wrapper (`ToolNode(awrap_tool_call=...)`) checks every call again at execution, including argument rules, because a model can still emit a call for a tool it was never shown. Any new tool-execution path must go through `PolicyGate.check`.

**Tool naming.** The canonical id is `server.tool` (`github.merge_pull_request`). It's used in grants, approval patterns and `audit_log`. Model APIs reject dots, so `ToolRegistry.add` renames the `BaseTool` to `server__tool`. Use `registry.by_model_name()` to map back. Local tools are registered under server `local`.

**Human approval** happens in the `approve` node (agent → approve → tools), never in `guarded`: LangGraph re-runs a node from the top on resume, so an `interrupt()` inside the tools node would re-run tool calls that already ran. `approve` has no side effects. It calls `interrupt()` once per risky call, so a run pauses on one approval at a time, and it stores the answers in `AgentState.approvals`. `guarded` applies them (no answer counts as a no) and writes the audit row. A paused run returns `pending_approval` (from the `__interrupt__` key). `AgentRuntime.resume` sends `Command(resume={"approved": bool})`. `send` raises `ApprovalPending` while a session is paused, and `resume` raises `NothingPending` when it isn't (both 409). Hitting the step limit raises `StepLimitReached` (422). The `agent` node passes the history through `close_tool_calls`, so a run that died between the model and the tools (crash, cancel) can't break the session.

**Streaming** (`AgentRuntime.stream` / `stream_resume`, `agent/events.py`). The same runs as `send`/`resume`, as typed `Event`s built from `graph.astream(stream_mode=["messages", "updates"])`: text and reasoning deltas come from `messages` (agent node only), while tool calls, tool results and interrupts come from `updates`, because streamed tool-call arguments arrive in fragments. Refusals raise before the first event (`run_started`); after it, failures become an `error` event through `classify_error`, which passes provider messages through and keeps unknown exceptions generic. Streamed runs go through `agent/runs.py`. `RunManager.start` pulls the first event in the request, so refusals stay HTTP errors, then runs the rest in a background task that appends numbered events to the session's `Run` buffer (a deque of `MAX_EVENTS`). The SSE response (`api/app.py::_follow`) is just a subscriber (`Run.subscribe(after, heartbeat=)`), so disconnecting doesn't stop the run. Each frame has `id: <run id>:<seq>`. `GET /sessions/{id}/events` reconnects from `Last-Event-ID` or `?after=`, sending `resync` first if missed events were dropped, and returns 204 if there's no run within `RETENTION`. `POST /sessions/{id}/cancel` cancels the task (`error` code `cancelled`). `RunManager.cancel` must close the event stream even if the task never started, or the session's run lock leaks. `Harness.runs` holds the manager, and the API lifespan closes it on shutdown. `AgentRuntime.history` (`GET /sessions/{id}/messages`) rebuilds the conversation from the checkpoint in the same shapes, whole instead of deltas (`user_message`, `thinking`, `text`, `tool_call`, `tool_result`, `approval_required`). The tool events come from the same `_step_events`, so live and replayed ones are identical. Tool names are mapped back with `tools.canonical_id`, not the run's tool set, so history still reads right after a server is removed. A new event type goes in the `events.py` docstring, `_step_events`/`_deltas`/`_history_events` and the README.

**Per-run context vs. checkpointed state.** `AgentContext` (user, session, is_admin, grants) is passed as `context=` on every invoke/resume and is not saved. Conversation messages are checkpointed by `langgraph-checkpoint-postgres`, with thread_id = `AgentSession.id`. Grants are loaded fresh on each run.

**Storage.** App tables live in `storage/models.py` and are managed by Alembic. Primary keys use Postgres 18's `uuidv7()`, so PG ≥ 18 is required. LangGraph owns its `checkpoint*` tables (created by `checkpointer.setup()` at startup). `migrations/env.py` excludes them from autogenerate; don't add them to models or migrations. Constraint names follow the `NAMING` convention; `PUT /credentials` upserts on `uq_credentials_user_id`.

**Concurrency.** Endpoints that start an agent run must give their request DB session back to the pool first (`own_session` calls `db.close()`), or each run pins a connection for its whole length and the pool runs dry. The checkpointer runs on its own psycopg pool (`bootstrap.open_checkpointer`). Pool sizes come from `DB_POOL_SIZE`, `DB_MAX_OVERFLOW` and `CHECKPOINT_POOL_SIZE`. `AgentRuntime` allows one run per session at a time; a second one raises `SessionBusy`, which the API returns as 409.

**Two DB drivers from one URL.** `Settings.sqlalchemy_url` (asyncpg, for app and Alembic) and `Settings.psycopg_url` (psycopg, for the checkpointer) are both derived from `DATABASE_URL`.

**Model layer.** Model ids are `<provider>/<model>`. Provider `kind` is one of `openai | anthropic | google | openai_compatible` (`base_url` + key covers Qwen, vLLM and similar). Retries come from each client's `max_retries`. The fallback is applied after `bind_tools`, because `RunnableWithFallbacks` can't bind tools. Cost uses `models.pricing` keyed by the model id the run used. Model choice: `ModelChoices` (in `llm.py`, built from config, no clients) says which ids users may pick (`models.allowed` globs, plus the default) and resolves a run's model: the session's `AgentSession.model`, then the user's `User.model`, then the default. A stored choice that's no longer allowed falls back instead of failing. The API passes the session's model into `send`/`resume`/`stream`, `AgentRuntime._context` resolves it into `AgentContext.model`, and the agent node calls `router.with_tools(tools, ctx.model)`. `ModelRouter.model(id)` builds each client once and caches it. The model used is in `RunResult.model`, `RunOut.model`, and the `run_started`/`done` events. Users' own keys (`keys.py`): a provider's `byok` is `off | optional | required`. `UserKeys.keys_for(user_id)` loads the user's keys for accepting providers. They're stored in `credentials` as `llm:<provider>`, which `${cred:NAME}` can't match, so they never reach MCP headers. `AgentRuntime._context` puts them in `AgentContext.api_keys` (`repr=False`, never checkpointed) and raises `MissingApiKey` (422) before the run when the chosen model's provider is `required` and the user has no key. `ModelRouter.with_tools(tools, model_id, keys=)` picks the key with `key_for`, caches clients per (model, sha256 of key) in an LRU of `CLIENT_CACHE_SIZE`, and skips a fallback whose provider is `required` without a user key. It doesn't build a `required` default at startup. `Usage.own_key` marks calls on a user's key. `PUT /me/keys/{provider}` takes `{api_key, model}` and saves only after `ModelRouter.check_key` succeeds: one call to that model, built uncached with `max_retries=0` and the kind's output-token limit (`MAX_TOKENS_PARAM`, `KEY_CHECK_MAX_TOKENS`) under `KEY_CHECK_TIMEOUT`. No DB connection is held during the call. Failures go through `classify_error` into a 422 `{detail, code, retryable}`, and the check's tokens go to `usage` (session NULL, `own_key`). Test routers must accept `with_tools(tools, model_id=None, **kwargs)`.

**MCP servers** (`tools/mcp.py`). Three kinds:
- *Shared catalog* entries (`mcp_servers` with no `${cred:NAME}`) load once at startup into `ToolRegistry`.
- *Per-user catalog* entries contain `${cred:NAME}`. Each run fills those from the user's `Credential` NAME, then the shared row (user_id NULL, set with `PUT /admin/credentials/{name}`), then, only with `multi_user` off, the env var NAME (`McpTools.env_fallback`). With `multi_user` on the env fallback would let one operator token act for every user, so it's ignored and a startup warning names the variables. Users connect with `PUT /mcp/catalog/{key}/credentials`. `GET /mcp/catalog` sets `uses_shared_credentials` when a server is connected through a credential that isn't the user's own.
- *Custom* servers live in `user_mcp_servers`, are private to their owner, use remote transports only, and store their headers Fernet-encrypted. `check_url` refuses non-public addresses unless `custom_mcp_servers.allow_private_networks` is on.

`McpTools.tools_for(user_id, own_servers=...)` resolves the full per-run tool set and caches each user's server tools by connection fingerprint (`CACHE_TTL`, and `ERROR_TTL` for failures). `AgentRuntime` puts that set in `AgentContext.tools`. `guarded` looks tools up there and passes them with `execute(request.override(tool=...))`, because the compiled `ToolNode` only knows the shared tools. Server names are reserved for `local` and catalog keys, and must match `SERVER_NAME`. Tools from a user's own servers have `user_added=True`: they skip grants, but approval patterns and `custom_mcp_servers.require_approval` still apply. Whether a user may have own servers at all is `PolicyGate.own_servers_allowed(is_admin, can_add_mcp_servers)`: never if `custom_mcp_servers.enabled` is off, otherwise everyone with `access_control` off, and admins plus users with `users.can_add_mcp_servers` with it on. It's enforced in four places: the add/edit endpoints (`_may_add_servers`), `tools_for` (rows skipped), and `gate.visible`/`gate.check` (`own_servers=` keyword, default False, so `user_added` tools are denied unless the caller says otherwise). `AgentContext.own_servers` carries it into the graph. List and delete stay open, so a user who loses the permission can clean up. Endpoints that probe a server open short DB sessions around the network call instead of holding one.

**Skills** (`skills.py`). A skill is a `SKILL.md` (front matter `name` + `description`, then instructions), validated by `parse_skill`. Shared skills load at startup from `skills.dir` (`<name>/SKILL.md`; a bad file is logged and skipped). Users' own live in `user_skills`, which stores the raw content and copies name/description for listing. They're private and can't reuse a shared name. `SkillStore.skills_for(user_id)` resolves a run's set, and `AgentRuntime._context` puts it in `AgentContext.skills`. The agent node appends `skills_prompt` (names and descriptions only) to the system prompt. When there are any skills, the run also gets `skill_tool(skills)`: a per-run `skills.load_skill` closed over that set, registered with `builtin=True`. The gate lets `builtin` tools skip grants (they read only the user's own data), but they still go through `check`, approval patterns and the audit log. `skills` and `local` are reserved server names.

**Extension points:** a new provider or catalog MCP server is a YAML entry. A new local tool is a `@local_tool` function in `tools/local.py`. A new shared skill is a `skills/<name>/SKILL.md`. A failing MCP server is logged and skipped.

## Testing notes

- Tests use the real dev database through the global `SessionLocal`, so pytest-asyncio runs one session-scoped event loop (set in `pyproject.toml`). Don't add per-test loops, or asyncpg connections break.
- `tests/test_streaming.py` uses `StreamingFake`, a chat model that really streams (reasoning, text, tool-call chunks), for event tests. The `user` fixture is in `tests/conftest.py`.
- `tests/test_agent.py` drives the real graph with `ScriptedRouter` (a stand-in for `ModelRouter`: `with_tools`, `primary_id`, `cost`) and `InMemorySaver`. Use that pattern for agent behaviour tests instead of calling real models.

## Known gaps

- No Web UI yet; only the API.
- Streamed runs and their event buffers are in-process (`RunManager`), so a reconnecting client must reach the same worker. Runs started with the blocking `/messages` endpoints can't be reconnected to or cancelled.
- `check_url` resolves the host when a server is added and when it is loaded, but every tool call connects again. DNS rebinding between those steps isn't blocked.
- The tool cache is in-process, so each worker loads a user's servers separately. An OAuth flow for MCP servers isn't implemented: only static headers and credentials.
- The per-session run lock is in-process. With several workers, two runs on one session can still overlap unless a session always goes to the same worker.
