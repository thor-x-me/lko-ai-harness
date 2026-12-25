"""Model layer. Adding a provider is a config entry; model ids are "<provider>/<model>".

Users may pick a model for themselves or a session from `models.allowed` (globs);
`ModelChoices` decides which choice a run gets, `ModelRouter` builds the clients.
"""

from __future__ import annotations

from collections.abc import Sequence
from fnmatch import fnmatchcase

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from harness.config import ModelsConfig, ProviderConfig


def _make(provider: ProviderConfig, model: str, max_retries: int) -> BaseChatModel:
    common = {"model": model, "max_retries": max_retries, **provider.extra}
    match provider.kind:
        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(api_key=provider.api_key or None, **common)
        case "openai" | "openai_compatible":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                api_key=provider.api_key or None, base_url=provider.base_url, **common
            )
        case "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(google_api_key=provider.api_key or None, **common)
    raise ValueError(f"unknown provider kind {provider.kind!r}")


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
        self._models: dict[str, BaseChatModel] = {}
        self.primary = self.model(cfg.default)  # fail at startup if the default is broken
        self.fallback = self.build(cfg.fallback) if cfg.fallback else None

    def build(self, model_id: str) -> BaseChatModel:
        provider_name, _, model = model_id.partition("/")
        if not model or provider_name not in self.cfg.providers:
            raise ValueError(
                f"model {model_id!r}: expected '<provider>/<model>' with a known provider"
            )
        return _make(self.cfg.providers[provider_name], model, self.cfg.max_retries)

    def model(self, model_id: str) -> BaseChatModel:
        """A client for model_id, built once and reused (clients are safe to share)."""
        if model_id not in self._models:
            self._models[model_id] = self.build(model_id)
        return self._models[model_id]

    def with_tools(self, tools: Sequence[BaseTool], model_id: str | None = None) -> Runnable:
        chosen = self.model(model_id or self.primary_id)
        bound = chosen.bind_tools(tools) if tools else chosen
        if self.fallback is None or model_id == self.cfg.fallback:
            return bound
        fb = self.fallback.bind_tools(tools) if tools else self.fallback
        return bound.with_fallbacks([fb])

    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        price = self.cfg.pricing.get(model_id)
        if price is None:
            return 0.0
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
