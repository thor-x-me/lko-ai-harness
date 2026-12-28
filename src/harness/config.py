"""Settings from the environment (.env) plus the YAML harness config."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://harness:harness@localhost:5434/harness"
    harness_config: Path = Path("config/harness.yaml")
    secret_key: str = ""
    admin_username: str = "admin"
    admin_password: str = "change-me"
    session_ttl_hours: int = 24
    # Connection pools, per process. Keep pool totals x workers under Postgres max_connections.
    db_pool_size: int = 20
    db_max_overflow: int = 10
    checkpoint_pool_size: int = 10
    # Where this server is reached from a browser; OAuth providers redirect users to
    # <public_base_url>/oauth/callback after they approve access to an MCP server.
    public_base_url: str = "http://127.0.0.1:8000"
    # Where the web app is (frontend/). Google sign-in sends the browser back there.
    # None: the build this server serves, <public_base_url>/app/.
    frontend_url: str | None = None
    # Google sign-in (google_login in harness.yaml): an OAuth client of type "Web
    # application", with <public_base_url>/auth/google/callback as a redirect URI.
    google_client_id: str = ""
    google_client_secret: str = ""

    @property
    def sqlalchemy_url(self) -> str:
        """URL for SQLAlchemy/Alembic (asyncpg driver)."""
        return re.sub(r"^postgres(ql)?(\+\w+)?://", "postgresql+asyncpg://", self.database_url)

    @property
    def psycopg_url(self) -> str:
        """URL for the LangGraph checkpointer (psycopg)."""
        return re.sub(r"^postgres(ql)?(\+\w+)?://", "postgresql://", self.database_url)


class Switches(BaseModel):
    multi_user: bool = False
    access_control: bool = False


class ProviderConfig(BaseModel):
    kind: Literal["openai", "anthropic", "google", "openai_compatible"]
    api_key: str | None = None
    base_url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    # Users' own API keys (PUT /me/keys/{provider}). off: the operator's key only.
    # optional: the user's key if they set one, else the operator's. required: users
    # must bring their own; the operator's key (api_key may be empty) is never used.
    byok: Literal["off", "optional", "required"] = "off"


class Pricing(BaseModel):
    input: float = 0.0
    output: float = 0.0


class ModelsConfig(BaseModel):
    default: str
    fallback: str | None = None
    # Models users may pick for themselves or a session, as globs over model ids,
    # e.g. ["openrouter/*", "anthropic/claude-*"]. The default is always allowed.
    allowed: list[str] = Field(default_factory=list)
    max_retries: int = 3
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    pricing: dict[str, Pricing] = Field(default_factory=dict)


class ApprovalConfig(BaseModel):
    require_for: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    max_steps: int = 25


class CustomMcpConfig(BaseModel):
    """Rules for MCP servers that users add for themselves."""

    enabled: bool = True
    # Remote transports only: stdio would run a user-supplied command on this host.
    transports: list[Literal["streamable_http", "sse"]] = ["streamable_http", "sse"]
    # Off: URLs that resolve to loopback, private, link-local or reserved addresses are refused.
    allow_private_networks: bool = False
    # On: every call to a user-added tool pauses for a human yes/no.
    require_approval: bool = False
    max_per_user: int = 20


class McpOAuthConfig(BaseModel):
    """OAuth for MCP servers (see tools/oauth.py)."""

    client_name: str = "lko-ai-harness"  # shown on providers' consent screens
    # After the callback, send the browser here with ?server=&status=connected|error
    # (&message=). None: show a small "you can close this window" page.
    return_url: str | None = None
    state_ttl_seconds: int = 600  # how long an authorization link stays valid


class GoogleLoginConfig(BaseModel):
    """Sign in with Google (multi_user only; harness/google_login.py)."""

    enabled: bool = False
    # Who may sign in for the first time, creating their account: Google Workspace
    # domains (checked against the token's `hd`) and single addresses. Anyone else
    # needs an account an admin made with their email (POST /admin/users).
    allowed_domains: list[str] = Field(default_factory=list)
    allowed_emails: list[str] = Field(default_factory=list)


class LoginLimitsConfig(BaseModel):
    """Failed sign-ins allowed per window (POST /auth/login and the OAuth sign-in form).
    Past a limit, sign-in is refused with 429 until the oldest failure leaves the window."""

    enabled: bool = True
    window_seconds: int = 900
    per_user_ip: int = 5  # one username from one address: password guessing
    per_ip: int = 30  # any usernames from one address: password spraying
    # One username from any address. High, so one client can't lock someone out.
    per_user: int = 100


class SkillsConfig(BaseModel):
    """Skills (see harness/skills.py)."""

    enabled: bool = True
    dir: Path = Path("skills")  # shared skills: <dir>/<name>/SKILL.md, loaded at startup
    user_skills: bool = True  # users may add their own through the API
    max_bytes: int = 64_000  # per SKILL.md
    max_per_user: int = 50


class HarnessConfig(BaseModel):
    switches: Switches = Field(default_factory=Switches)
    models: ModelsConfig
    # The catalog. An entry with ${cred:NAME} in it is connected per user (see tools/mcp.py).
    mcp_servers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    custom_mcp_servers: CustomMcpConfig = Field(default_factory=CustomMcpConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    mcp_oauth: McpOAuthConfig = Field(default_factory=McpOAuthConfig)
    login_limits: LoginLimitsConfig = Field(default_factory=LoginLimitsConfig)
    google_login: GoogleLoginConfig = Field(default_factory=GoogleLoginConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


_ENV_REF = re.compile(r"\$\{(\w+)\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_harness_config(path: Path) -> HarnessConfig:
    raw = yaml.safe_load(path.read_text()) or {}
    return HarnessConfig.model_validate(_expand(raw))


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    # Make .env values visible to ${VAR} expansion in the YAML.
    from dotenv import dotenv_values

    for key, value in dotenv_values(".env").items():
        if value is not None:
            os.environ.setdefault(key, value)
    return settings


@lru_cache
def get_config() -> HarnessConfig:
    return load_harness_config(get_settings().harness_config)
