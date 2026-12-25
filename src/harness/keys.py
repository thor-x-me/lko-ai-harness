"""Users' own model-provider API keys ("bring your own key").

A provider whose `byok` is optional or required accepts a user's key
(PUT /me/keys/{provider}). Keys are stored Fernet-encrypted in `credentials` as
`llm:<provider>`. MCP placeholders (`${cred:NAME}`) only match word characters, so a
model key can never be filled into an MCP server's headers.

Each run loads the user's keys into `AgentContext.api_keys` (not checkpointed, not
in its repr), and the model router uses a user's key for its provider when allowed.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import ModelsConfig
from harness.security import decrypt
from harness.storage import Credential

PREFIX = "llm:"


def credential_name(provider: str) -> str:
    return f"{PREFIX}{provider}"


class UserKeys:
    def __init__(self, cfg: ModelsConfig, sessionmaker: async_sessionmaker[AsyncSession]):
        self.cfg = cfg
        self.sessionmaker = sessionmaker

    def accepts(self, provider: str) -> bool:
        """Does this provider take users' own keys?"""
        p = self.cfg.providers.get(provider)
        return p is not None and p.byok != "off"

    @property
    def providers(self) -> list[str]:
        return [name for name in self.cfg.providers if self.accepts(name)]

    async def keys_for(self, user_id: UUID) -> dict[str, str]:
        """provider -> the user's key, for providers that accept one."""
        names = {credential_name(p): p for p in self.providers}
        if not names:
            return {}
        async with self.sessionmaker() as db:
            rows = await db.scalars(
                select(Credential).where(Credential.user_id == user_id, Credential.name.in_(names))
            )
            return {names[r.name]: decrypt(r.ciphertext) for r in rows}
