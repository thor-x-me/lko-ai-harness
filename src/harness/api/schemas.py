from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class LoginIn(BaseModel):
    username: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SessionIn(BaseModel):
    title: str | None = None
    model: str | None = None  # a model id from GET /models; None = your default


class SessionPatch(BaseModel):
    # Only the fields you send change; send "model": null to go back to your default.
    title: str | None = None
    model: str | None = None


class SessionOut(BaseModel):
    id: UUID
    title: str | None
    model: str | None  # the session's own choice; None = your default


class ModelsOut(BaseModel):
    default: str
    allowed: list[str]  # globs over model ids, e.g. "openrouter/*"; the default is always ok


class ApiKeyIn(BaseModel):
    api_key: str = Field(min_length=1)
    # A model of this provider to test the key with (one call, a few tokens), from
    # GET /models. The key is saved only if the call succeeds.
    model: str


class ApiKeyCheckOut(BaseModel):
    provider: str
    model: str  # the model the key was tested with
    input_tokens: int  # what the test call used, billed to your key
    output_tokens: int


class ApiKeyCheckFailed(BaseModel):
    detail: str
    code: str  # provider_auth (key rejected), provider_error, rate_limited, timeout, ...
    retryable: bool


class ApiKeyOut(BaseModel):
    provider: str
    byok: Literal["optional", "required"]  # required: you must add a key to use it
    has_key: bool  # the key itself is never returned


class ModelPrefIn(BaseModel):
    model: str | None  # None = the configured default


class MessageIn(BaseModel):
    text: str


class ApprovalIn(BaseModel):
    approved: bool


class RunOut(BaseModel):
    reply: str
    pending_approval: list[dict[str, Any]]
    model: str | None  # the model id that answered


class EventOut(BaseModel):
    type: str  # user_message, thinking, text, tool_call, tool_result, approval_required
    data: dict[str, Any]


class HistoryOut(BaseModel):
    session_id: UUID
    title: str | None
    status: Literal["idle", "running", "paused"]
    pending_approval: list[dict[str, Any]]
    items: list[EventOut]
    # Older turns exist: GET again with ?before=<this>. None: items start at the beginning.
    before: str | None = None


class SkillIn(BaseModel):
    content: str  # the whole SKILL.md: front matter (name, description), then instructions


class SkillPatch(BaseModel):
    enabled: bool


class SkillOut(BaseModel):
    name: str
    description: str
    source: Literal["shared", "own"]
    enabled: bool


class SkillDetailOut(SkillOut):
    content: str


class ToolOut(BaseModel):
    id: str
    description: str


class UserIn(BaseModel):
    username: str
    # At least one: a password, or an email that lets this person sign in with Google
    # (when google_login is on). A user with no password can only use Google.
    password: str | None = None
    email: str | None = Field(default=None, max_length=254, pattern=r"^[^@\s]+@[^@\s]+$")
    is_admin: bool = False
    can_add_mcp_servers: bool = False


class UserPatch(BaseModel):
    is_admin: bool | None = None
    can_add_mcp_servers: bool | None = None
    # Lets an existing account sign in with Google; "" removes it (and the link).
    email: str | None = Field(default=None, max_length=254, pattern=r"^$|^[^@\s]+@[^@\s]+$")


class UserOut(BaseModel):
    id: UUID
    username: str
    is_admin: bool
    can_add_mcp_servers: bool  # the stored flag; see MeOut for what it means right now
    email: str | None = None
    google_linked: bool = False  # has signed in with Google


class MeOut(BaseModel):
    id: UUID
    username: str
    is_admin: bool
    may_add_mcp_servers: bool  # effective: the flag, the switches and custom_mcp_servers.enabled
    model: str | None  # your stored preference; None = the default
    effective_model: str | None  # what new sessions use (falls back if no longer allowed)


class GrantIn(BaseModel):
    user_id: UUID
    server: str
    tool: str = "*"
    arg_rules: dict[str, list[str]] = Field(default_factory=dict)


class CredentialIn(BaseModel):
    name: str
    value: str


class SharedCredentialIn(BaseModel):
    value: str


class McpCatalogOut(BaseModel):
    key: str
    title: str
    description: str
    credentials: list[str]  # names the user supplies to connect; empty = shared by everyone
    connected: bool
    oauth: bool  # connects with OAuth: POST /mcp/catalog/{key}/oauth
    # Connected through a credential that isn't the user's own (shared by an admin, or
    # the environment in single-user mode): calls act as that account, not the user.
    uses_shared_credentials: bool


class McpCredentialsIn(BaseModel):
    values: dict[str, str]


class McpToolsOut(BaseModel):
    server: str
    tools: list[str]
    # Set when the server uses OAuth and the user still has to approve access: open it
    # in a browser. The tools are listed on the first run after that.
    authorization_url: str | None = None


class McpOAuthStartOut(BaseModel):
    server: str
    authorization_url: str  # open in a browser; valid for mcp_oauth.state_ttl_seconds


class UserMcpServerIn(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    transport: Literal["streamable_http", "sse"] = "streamable_http"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)  # put secrets here, not in the url
    # "oauth": saved without connecting, and the response has an authorization_url.
    auth: Literal["headers", "oauth"] = "headers"


class UserMcpServerPatch(BaseModel):
    url: str | None = None
    headers: dict[str, str] | None = None  # replaces all headers
    enabled: bool | None = None


class UserMcpServerOut(BaseModel):
    name: str
    transport: str
    url: str
    header_names: list[str]  # values are never returned
    auth: str
    oauth_connected: bool | None  # None for servers that use headers
    enabled: bool
    last_error: str | None
