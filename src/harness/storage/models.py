"""Database tables.

Agent conversation state (LangGraph checkpoints) lives in tables managed by
langgraph-checkpoint-postgres; `AgentSession.id` is the LangGraph thread_id.
Primary keys use Postgres 18's built-in uuidv7(), which sorts by creation time.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSONB}


Base.metadata.naming_convention = NAMING


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()"))


def _created() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = _uuid_pk()
    username: Mapped[str] = mapped_column(String(120), unique=True)
    password_hash: Mapped[str | None] = mapped_column(Text)
    is_admin: Mapped[bool] = mapped_column(server_default=text("false"))
    # May add and use their own MCP servers when access_control is on (see PolicyGate).
    can_add_mcp_servers: Mapped[bool] = mapped_column(server_default=text("false"))
    model: Mapped[str | None] = mapped_column(String(200))  # preferred model id, or default
    # Google sign-in: a user is found by `google_sub` (Google's stable id), else by a
    # verified email matching `email` (lowercased), which then links the account.
    email: Mapped[str | None] = mapped_column(String(254), unique=True)
    google_sub: Mapped[str | None] = mapped_column(String(255), unique=True)
    created_at: Mapped[datetime] = _created()


class GoogleLoginFlow(Base):
    """A Google sign-in that was started and not finished, found by the SHA-256 of its
    `state`. Holds the PKCE verifier, nonce and where to go after, encrypted."""

    __tablename__ = "google_login_flows"

    id: Mapped[uuid.UUID] = _uuid_pk()
    state_hash: Mapped[str] = mapped_column(String(64), unique=True)
    flow_ciphertext: Mapped[bytes] = mapped_column(LargeBinary)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created()


class AuthToken(Base):
    """Login sessions (multi_user on). Only the token's SHA-256 is stored.

    scope "api": a bearer token from POST /auth/login. "login_code": a one-time,
    short-lived code from Google sign-in, exchanged for an api token. "browser": the cookie that
    signs a browser in for the OAuth pages only (api/oauth_pages.py); never accepted
    as API auth."""

    __tablename__ = "auth_tokens"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    scope: Mapped[str] = mapped_column(String(16), server_default="api")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created()


class SessionRun(Base):
    """Which worker is running a session (agent/leases.py). A lease: the holder renews
    `expires_at` while its run lives, so a worker that dies frees the session within
    the lease's TTL. `cancel_requested` asks the holder to stop the run."""

    __tablename__ = "session_runs"

    # No foreign key: a lease outlives nothing, and runs only need the id.
    session_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    holder: Mapped[str] = mapped_column(String(80))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cancel_requested: Mapped[bool] = mapped_column(server_default=text("false"))
    started_at: Mapped[datetime] = _created()


class LoginFailure(Base):
    """A failed sign-in, kept for LoginLimitsConfig.window_seconds (harness/logins.py).
    `username` is as typed, lowercased, whether or not such a user exists."""

    __tablename__ = "login_failures"
    __table_args__ = (
        Index("ix_login_failures_username_failed_at", "username", "failed_at"),
        Index("ix_login_failures_ip_failed_at", "ip", "failed_at"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    username: Mapped[str] = mapped_column(String(150))
    ip: Mapped[str] = mapped_column(String(64))
    failed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AgentSession(Base):
    """A conversation. Its id is the LangGraph thread_id."""

    __tablename__ = "agent_sessions"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str | None] = mapped_column(String(200))
    model: Mapped[str | None] = mapped_column(String(200))  # overrides the user's choice
    created_at: Mapped[datetime] = _created()


class Credential(Base):
    """An encrypted secret (API key, token). user_id NULL = shared by everyone."""

    __tablename__ = "credentials"
    __table_args__ = (UniqueConstraint("user_id", "name", postgresql_nulls_not_distinct=True),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))  # e.g. "GITHUB_TOKEN"
    ciphertext: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = _created()


class UserMcpServer(Base):
    """An MCP server a user added for themselves; only that user's runs see its tools.

    Remote transports only. Headers usually carry the secret, so they are stored
    Fernet-encrypted as a JSON object; the URL is stored as given.
    """

    __tablename__ = "user_mcp_servers"
    __table_args__ = (UniqueConstraint("user_id", "name"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(40))  # the `server` part of `server.tool`
    transport: Mapped[str] = mapped_column(String(32))
    url: Mapped[str] = mapped_column(Text)
    headers_ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    # "headers": static headers above. "oauth": an OAuth token (McpOAuthToken) is sent.
    auth: Mapped[str] = mapped_column(String(16), server_default="headers")
    enabled: Mapped[bool] = mapped_column(server_default=text("true"))
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class UserSkill(Base):
    """A skill a user added for themselves (harness/skills.py). `content` is the SKILL.md
    as given; name and description are copied from its front matter for listing."""

    __tablename__ = "user_skills"
    __table_args__ = (UniqueConstraint("user_id", "name"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(server_default=text("true"))
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class McpOAuthToken(Base):
    """A user's OAuth authorization with one MCP server (tools/oauth.py): the client
    registration, the endpoints found by discovery, and the tokens. Secrets are stored
    Fernet-encrypted as JSON. `server` is a catalog key or the user's own server name."""

    __tablename__ = "mcp_oauth_tokens"
    __table_args__ = (UniqueConstraint("user_id", "server"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    server: Mapped[str] = mapped_column(String(40))
    server_url: Mapped[str] = mapped_column(Text)
    issuer: Mapped[str] = mapped_column(Text)
    token_endpoint: Mapped[str] = mapped_column(Text)
    resource: Mapped[str | None] = mapped_column(Text)
    scope: Mapped[str | None] = mapped_column(Text)
    client_ciphertext: Mapped[bytes] = mapped_column(LargeBinary)  # client_id, secret, method
    # A worker refreshing the token claims it until then, so workers don't refresh at
    # once (with rotating refresh tokens, the loser's refresh token is already spent).
    refreshing_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    token_ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)  # access, refresh
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class McpOAuthPending(Base):
    """An authorization a user started and hasn't finished. Found by the SHA-256 of the
    OAuth `state` it sent; used once, and only until it expires."""

    __tablename__ = "mcp_oauth_pending"

    id: Mapped[uuid.UUID] = _uuid_pk()
    state_hash: Mapped[str] = mapped_column(String(64), unique=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    server: Mapped[str] = mapped_column(String(40))
    # Everything discovery found plus the PKCE verifier; the token row is written from
    # it only once the user approves, so an abandoned attempt changes nothing.
    flow_ciphertext: Mapped[bytes] = mapped_column(LargeBinary)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created()


class Grant(Base):
    """Access-control grant: server > tool > arguments.

    tool: a glob over tool names on that server ("*" = all).
    arg_rules: {arg_name: [glob, ...]}; each listed arg must match one glob,
    e.g. {"repo": ["my-org/*"]}.
    """

    __tablename__ = "grants"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    server: Mapped[str] = mapped_column(String(120))
    tool: Mapped[str] = mapped_column(String(200), server_default="*")
    arg_rules: Mapped[dict[str, Any]] = mapped_column(server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = _created()


class AuditLog(Base):
    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_log_user_ts", "user_id", "ts"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    session_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    event: Mapped[str] = mapped_column(String(50))  # tool_call, login, ...
    tool: Mapped[str | None] = mapped_column(String(200))
    decision: Mapped[str | None] = mapped_column(String(30))  # allowed, denied, approved, rejected
    detail: Mapped[dict[str, Any]] = mapped_column(server_default=text("'{}'::jsonb"))


class Usage(Base):
    __tablename__ = "usage"
    __table_args__ = (Index("ix_usage_user_ts", "user_id", "ts"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    session_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    model: Mapped[str] = mapped_column(String(200))
    input_tokens: Mapped[int] = mapped_column(Integer, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, server_default="0")
    own_key: Mapped[bool] = mapped_column(server_default=text("false"))  # user's API key
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default="0")
