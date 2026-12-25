"""Model layer. Adding a provider is a config entry; model ids are "<provider>/<model>".

Users may pick a model for themselves or a session from `models.allowed` (globs);
`ModelChoices` decides which choice a run gets, `ModelRouter` builds the clients.

Users may also bring their own API key for a provider whose `byok` is optional or
required (harness/keys.py stores them). A run passes the user's keys to
`ModelRouter.with_tools`, which uses a user's key for its provider when allowed.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from harness.config import ModelsConfig, ProviderConfig

CLIENT_CACHE_SIZE = 256  # clients per process, across models and users' keys
KEY_CHECK_TIMEOUT = 30.0  # seconds for the test call when a user adds a key
KEY_CHECK_MAX_TOKENS = 16  # keeps the test call to a few tokens
# What each provider kind calls its output-token limit.
MAX_TOKENS_PARAM = {
    "anthropic": "max_tokens",
    "openai": "max_tokens",
    "openai_compatible": "max_tokens",
    "google": "max_output_tokens",
}


def _make(
    provider: ProviderConfig,
    model: str,
    max_retries: int,
    api_key: str | None = None,
    **overrides,
) -> BaseChatModel:
    """A client for one model. api_key: a user's own key; default the operator's."""
    key = api_key or provider.api_key or None
    common = {"model": model, "max_retries": max_retries, **provider.extra, **overrides}
    match provider.kind:
        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(api_key=key, **common)
        case "openai" | "openai_compatible":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(api_key=key, base_url=provider.base_url, **common)
        case "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(google_api_key=key, **common)
    raise ValueError(f"unknown provider kind {provider.kind!r}")


def provider_of(model_id: str) -> str:
    return model_id.partition("/")[0]


class ModelChoices:
    """Which model ids users may pick, and which one a run gets."""

    def __init__(self, cfg: ModelsConfig):
        self.cfg = cfg
        self.default = cfg.default

    def allowed(self, model_id: str) -> bool:
        provider, _, model = model_id.partition("/")
        if not model or provider not in self.cfg.providers:
            return False
        return model_id == self.default or any(fnmatchcase(model_id, p) for p in self.cfg.allowed)

    def missing_key(self, model_id: str, keys: Mapping[str, str]) -> str | None:
        """The provider whose key the user must bring for model_id, if they haven't."""
        provider = provider_of(model_id)
        cfg = self.cfg.providers.get(provider)
        if cfg is not None and cfg.byok == "required" and provider not in keys:
            return provider
        return None

    def resolve(self, *preferences: str | None) -> str:
        """The first preference still allowed (most specific first), else the default.
        A stored choice the admin has since disallowed falls back instead of failing."""
        for model_id in preferences:
            if model_id and self.allowed(model_id):
                return model_id
        return self.default


class ModelRouter:
    """Builds models (with retries) on demand, plus an optional fallback model."""

    def __init__(self, cfg: ModelsConfig):
        self.cfg = cfg
        self.primary_id = cfg.default
        self._models: OrderedDict[tuple[str, str | None], BaseChatModel] = OrderedDict()
        # Fail at startup if the default is broken, unless users bring the key for it.
        if self._byok(cfg.default) != "required":
            self.primary = self.model(cfg.default)

    def _byok(self, model_id: str) -> str:
        provider = self.cfg.providers.get(provider_of(model_id))
        return provider.byok if provider else "off"

    def build(self, model_id: str, api_key: str | None = None) -> BaseChatModel:
        provider_name, _, model = model_id.partition("/")
        if not model or provider_name not in self.cfg.providers:
            raise ValueError(
                f"model {model_id!r}: expected '<provider>/<model>' with a known provider"
            )
        provider = self.cfg.providers[provider_name]
        return _make(provider, model, self.cfg.max_retries, api_key)

    async def check_key(self, model_id: str, api_key: str) -> AIMessage:
        """Make one small call to model_id with a user's key, to prove the key works
        before it is saved. Raises what the provider raised (see events.classify_error).
        The client isn't cached: a key that fails must leave nothing behind."""
        provider_name, _, model = model_id.partition("/")
        provider = self.cfg.providers[provider_name]
        limit = {MAX_TOKENS_PARAM[provider.kind]: KEY_CHECK_MAX_TOKENS}
        client = _make(provider, model, 0, api_key, **limit)
        async with asyncio.timeout(KEY_CHECK_TIMEOUT):
            return await client.ainvoke([HumanMessage("Reply with OK.")])

    def model(self, model_id: str, api_key: str | None = None) -> BaseChatModel:
        """A client for model_id with api_key (None: the operator's), built once and
        reused. Keyed by the key's hash, and least-recently-used clients are dropped."""
        cache_key = (model_id, hashlib.sha256(api_key.encode()).hexdigest() if api_key else None)
        if cache_key in self._models:
            self._models.move_to_end(cache_key)
        else:
            self._models[cache_key] = self.build(model_id, api_key)
            while len(self._models) > CLIENT_CACHE_SIZE:
                self._models.popitem(last=False)
        return self._models[cache_key]

    def key_for(self, model_id: str, keys: Mapping[str, str]) -> str | None:
        """The user's key to use for model_id, or None for the operator's."""
        if self._byok(model_id) == "off":
            return None
        return keys.get(provider_of(model_id))

    def usable(self, model_id: str, keys: Mapping[str, str]) -> bool:
        """False when the provider needs the user's own key and they have none."""
        return self._byok(model_id) != "required" or provider_of(model_id) in keys

    def with_tools(
        self,
        tools: Sequence[BaseTool],
        model_id: str | None = None,
        keys: Mapping[str, str] | None = None,
    ) -> Runnable:
        keys = keys or {}
        model_id = model_id or self.primary_id
        chosen = self.model(model_id, self.key_for(model_id, keys))
        bound = chosen.bind_tools(tools) if tools else chosen
        fb_id = self.cfg.fallback
        # No fallback onto a provider that needs a key the user hasn't given: it
        # would either fail or charge the operator for what the user should pay.
        if not fb_id or fb_id == model_id or not self.usable(fb_id, keys):
            return bound
        fb = self.model(fb_id, self.key_for(fb_id, keys))
        return bound.with_fallbacks([fb.bind_tools(tools) if tools else fb])

    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        price = self.cfg.pricing.get(model_id)
        if price is None:
            return 0.0
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
