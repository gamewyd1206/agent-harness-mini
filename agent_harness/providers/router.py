"""High-availability provider router with circuit breaker and token cost ledger."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any
from urllib import error as urllib_error

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, Usage
from .base import BaseProvider, ProviderHTTPError


@dataclass(frozen=True)
class ModelPricing:
    """USD price per 1 million input/output tokens."""

    input_per_1m: float
    output_per_1m: float


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4o": ModelPricing(2.50, 10.00),
    "deepseek-chat": ModelPricing(0.27, 1.10),
    "deepseek-reasoner": ModelPricing(0.55, 2.19),
    "claude-sonnet-4-20250514": ModelPricing(3.00, 15.00),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00),
    "qwen-max": ModelPricing(1.60, 6.40),
    "mock:demo": ModelPricing(0.0, 0.0),
}


class CostLedger:
    """Estimates USD run cost from provider/model name and token usage."""

    def __init__(self, pricing: dict[str, ModelPricing] | None = None) -> None:
        self.pricing: dict[str, ModelPricing] = dict(DEFAULT_PRICING)
        if pricing:
            self.pricing.update(pricing)

    def _lookup(self, provider_name: str) -> ModelPricing | None:
        if provider_name in self.pricing:
            return self.pricing[provider_name]
        model_part = provider_name.split(":", 1)[1] if ":" in provider_name else provider_name
        if model_part in self.pricing:
            return self.pricing[model_part]
        for key, price in self.pricing.items():
            if model_part.startswith(key) or provider_name.startswith(key):
                return price
        return None

    def estimate_cost(self, provider_name: str, usage: Usage) -> float:
        price = self._lookup(provider_name)
        if price is None:
            return 0.0
        prompt_cost = (usage.prompt_tokens * price.input_per_1m) / 1_000_000.0
        completion_cost = (usage.completion_tokens * price.output_per_1m) / 1_000_000.0
        return prompt_cost + completion_cost


class ProviderRouter(BaseProvider):
    """Routes calls across ordered primary/fallback providers with a simple circuit breaker."""

    def __init__(
        self,
        providers: list[BaseProvider],
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("ProviderRouter requires at least one provider.")
        self.providers = list(providers)
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_s = max(0.0, cooldown_s)
        self.name = f"router({','.join(p.name for p in self.providers)})"
        self.last_used_provider: str = self.providers[0].name
        self.fallback_events: list[dict[str, Any]] = []
        self._failures: dict[int, int] = {i: 0 for i in range(len(self.providers))}
        self._open_until: dict[int, float] = {i: 0.0 for i in range(len(self.providers))}

    @staticmethod
    def _should_failover(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            # Malformed request (400) is a caller/payload issue; auth/rate-limit/5xx can fail over.
            return exc.status_code != 400
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    def circuit_open(self, index: int) -> bool:
        return time.monotonic() < self._open_until.get(index, 0.0)

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        now = time.monotonic()
        healthy_indices = [i for i in range(len(self.providers)) if now >= self._open_until.get(i, 0.0)]
        # Half-open recovery: if all circuits are open, try all providers in order
        candidate_indices = healthy_indices if healthy_indices else list(range(len(self.providers)))

        last_err: Exception | None = None
        for pos, idx in enumerate(candidate_indices):
            provider = self.providers[idx]
            try:
                response = provider.generate(messages, tools)
                self._failures[idx] = 0
                self._open_until[idx] = 0.0
                self.last_used_provider = provider.name
                return response
            except Exception as exc:
                last_err = exc
                if not self._should_failover(exc):
                    raise
                self._failures[idx] = self._failures.get(idx, 0) + 1
                if self._failures[idx] >= self.failure_threshold:
                    self._open_until[idx] = time.monotonic() + self.cooldown_s
                if pos + 1 < len(candidate_indices):
                    next_provider = self.providers[candidate_indices[pos + 1]]
                    self.fallback_events.append(
                        {
                            "from": provider.name,
                            "to": next_provider.name,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

        assert last_err is not None
        raise last_err
