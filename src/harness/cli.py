"""Command line: `uv run harness --help`."""

from __future__ import annotations

import asyncio
from uuid import UUID

import typer

app = typer.Typer(no_args_is_help=True, help="GitHub agent harness")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("harness.api.app:app", host=host, port=port, reload=reload)


@app.command()
def tools() -> None:
    """List the tools the built-in admin gets (local, catalog and their own MCP servers)."""

    async def main() -> None:
        from harness.config import get_config
        from harness.db import SessionLocal
        from harness.identity import ensure_admin
        from harness.tools import ToolRegistry
        from harness.tools.mcp import McpTools

        async with SessionLocal() as db:
            admin = await ensure_admin(db)
        registry = ToolRegistry()
        registry.load_local()
        mcp = McpTools(registry, get_config(), SessionLocal)
        await registry.load_mcp(mcp.shared_connections())
        for t in await mcp.tools_for(admin.id):
            typer.echo(
                f"{t.id:45} {t.tool.description.splitlines()[0] if t.tool.description else ''}"
            )

    asyncio.run(main())


@app.command()
def chat(session: str | None = typer.Option(None, help="Resume an existing session id")) -> None:
    """Chat with the agent in the terminal, as the built-in admin user."""

    async def main() -> None:
        from harness.agent import StepLimitReached
        from harness.bootstrap import build_harness
        from harness.db import SessionLocal
        from harness.identity import Identity, ensure_admin
        from harness.storage import AgentSession

        async with SessionLocal() as db:
            admin = await ensure_admin(db)
            if session:
                session_id = UUID(session)
            else:
                row = AgentSession(user_id=admin.id, title="cli")
                db.add(row)
                await db.commit()
                session_id = row.id
        who = Identity(user_id=admin.id, username=admin.username, is_admin=True)
        typer.echo(f"session {session_id}  (Ctrl-D to quit)")

        async with build_harness() as h:

            async def answer(pending: list[dict]) -> None:
                # Approvals come one at a time; each answer may pause on the next.
                while pending:
                    req = pending[0]
                    ok = typer.confirm(f"approve {req['tool']} {req['args']}?")
                    result = await h.runtime.resume(who, session_id, ok)
                    pending = result.pending_approval
                typer.echo(f"agent> {result.reply}")

            # A resumed session may have been left paused on an approval.
            if pending := await h.runtime.pending_approval(session_id):
                await answer(pending)

            while True:
                try:
                    text = (await asyncio.to_thread(input, "you> ")).strip()
                except EOFError:
                    break
                if not text:
                    continue
                try:
                    result = await h.runtime.send(who, session_id, text)
                except StepLimitReached:
                    typer.echo("agent> (stopped: step limit reached; send a message to continue)")
                    continue
                if result.pending_approval:
                    await answer(result.pending_approval)
                else:
                    typer.echo(f"agent> {result.reply}")

    asyncio.run(main())


if __name__ == "__main__":
    app()
