"""Model layer. Adding a provider is a config entry; model ids are "<provider>/<model>"."""

from __future__ import annotations

from collections.abc import Sequence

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


class ModelRouter:
    """Builds the configured model (with retries) plus an optional fallback model."""

    def __init__(self, cfg: ModelsConfig):
        self.cfg = cfg
        self.primary_id = cfg.default
        self.primary = self.build(cfg.default)
        self.fallback = self.build(cfg.fallback) if cfg.fallback else None

    def build(self, model_id: str) -> BaseChatModel:
        provider_name, _, model = model_id.partition("/")
        if not model or provider_name not in self.cfg.providers:
            raise ValueError(
                f"model {model_id!r}: expected '<provider>/<model>' with a known provider"
            )
        return _make(self.cfg.providers[provider_name], model, self.cfg.max_retries)

    def with_tools(self, tools: Sequence[BaseTool]) -> Runnable:
        bound = self.primary.bind_tools(tools) if tools else self.primary
        if self.fallback is None:
            return bound
        fb = self.fallback.bind_tools(tools) if tools else self.fallback
        return bound.with_fallbacks([fb])

    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        price = self.cfg.pricing.get(model_id)
        if price is None:
            return 0.0
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
