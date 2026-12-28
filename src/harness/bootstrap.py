"""Wires config -> models, tools, policy, checkpointer -> agent runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from harness.agent import AgentRuntime, build_graph
from harness.agent.leases import RunLeases
from harness.agent.runs import RunManager
from harness.config import HarnessConfig, get_config, get_settings
from harness.db import SessionLocal
from harness.google_login import GoogleLogin
from harness.keys import UserKeys
from harness.llm import ModelChoices, ModelRouter
from harness.policy import PolicyGate
from harness.skills import SkillStore
from harness.tools import ToolRegistry
from harness.tools.mcp import McpTools


@dataclass
class Harness:
    runtime: AgentRuntime
    registry: ToolRegistry
    gate: PolicyGate
    mcp: McpTools
    skills: SkillStore | None = None
    models: ModelChoices | None = None
    keys: UserKeys | None = None
    router: ModelRouter | None = None
    runs: RunManager = field(default_factory=RunManager)  # streamed runs, for reconnecting
    google: GoogleLogin | None = None  # sign in with Google; None in tests


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """LangGraph checkpointer on a connection pool, so concurrent runs don't queue on one socket."""
    settings = get_settings()
    async with AsyncConnectionPool(
        settings.psycopg_url,
        max_size=settings.checkpoint_pool_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await checkpointer.setup()  # creates/upgrades LangGraph's own checkpoint tables
        yield checkpointer


def google_login(cfg: HarnessConfig) -> GoogleLogin:
    settings = get_settings()
    return GoogleLogin(
        cfg.google_login,
        SessionLocal,
        client_id=settings.google_client_id,
        client_secret=settings.google_client_secret,
        redirect_uri=settings.public_base_url.rstrip("/") + "/auth/google/callback",
    )


@asynccontextmanager
async def build_harness() -> AsyncIterator[Harness]:
    cfg = get_config()

    registry = ToolRegistry()
    registry.load_local()
    mcp = McpTools(registry, cfg, SessionLocal)
    await registry.load_mcp(mcp.shared_connections())

    gate = PolicyGate(cfg, SessionLocal)
    router = ModelRouter(cfg.models)
    models = ModelChoices(cfg.models)
    keys = UserKeys(cfg.models, SessionLocal)
    skills = SkillStore(cfg.skills, SessionLocal)
    leases = RunLeases(SessionLocal)  # one run per session across workers
    runs = RunManager()
    leases.on_cancel = runs.cancel  # a cancel asked on another worker, or a lost lease

    async with open_checkpointer() as checkpointer:
        graph = build_graph(
            router=router,
            registry=registry,
            gate=gate,
            sessionmaker=SessionLocal,
            agent_cfg=cfg.agent,
            checkpointer=checkpointer,
        )
        yield Harness(
            runtime=AgentRuntime(
                graph,
                gate,
                mcp,
                cfg.agent.max_steps,
                skills=skills,
                models=models,
                keys=keys,
                leases=leases,
            ),
            registry=registry,
            gate=gate,
            mcp=mcp,
            skills=skills,
            models=models,
            keys=keys,
            router=router,
            runs=runs,
            google=google_login(cfg),
        )
