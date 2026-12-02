"""Part 1: Thin LLM integration client with retry, fallback, and token tracking.

Written against a simple provider interface (`complete(prompt, case_note) -> LLMResponse`)
so FakeLLMProvider can be swapped for a real Claude/OpenAI/Together adapter without
changing any caller code.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Protocol, Tuple

from config import (
    FALLBACK_PROVIDER_CONFIG,
    MAX_PRIMARY_RETRIES,
    PRIMARY_PROVIDER_CONFIG,
    RETRY_BACKOFF_SECONDS,
    ProviderConfig,
)
from fake_provider import FakeLLMProvider, LLMError, LLMResponse


class LLMProvider(Protocol):
    """Minimal provider contract shared by fake and real LLM endpoints."""

    name: str

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        ...


@dataclass
class UsageStats:
    """Cumulative token, call, and cost counters."""

    calls: int = 0
    transient_errors: int = 0
    fallback_calls: int = 0
    fail_safe_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class ClientCallResult:
    """Result of one client.complete(...) invocation."""

    response: LLMResponse | None
    provider_used: str  # primary name, fallback name, or "fail-safe"
    feature: str
    primary_attempts: int
    fallback_used: bool
    failed_safe: bool
    cost_usd: float
    error: str | None = None


def calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Calculate dollar cost from token counts and per-1M rates."""
    return (
        (input_tokens / 1_000_000) * input_cost_per_1m
        + (output_tokens / 1_000_000) * output_cost_per_1m
    )


class ResilientLLMClient:
    """Wraps a primary and fallback provider with retries, tracking, and fail-safe."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider,
        primary_rates: Tuple[float, float] = (
            PRIMARY_PROVIDER_CONFIG.input_cost_per_1m,
            PRIMARY_PROVIDER_CONFIG.output_cost_per_1m,
        ),
        fallback_rates: Tuple[float, float] = (
            FALLBACK_PROVIDER_CONFIG.input_cost_per_1m,
            FALLBACK_PROVIDER_CONFIG.output_cost_per_1m,
        ),
        max_primary_retries: int = MAX_PRIMARY_RETRIES,
        backoff_seconds: Tuple[float, ...] = RETRY_BACKOFF_SECONDS,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.rates = {
            primary.name: primary_rates,
            fallback.name: fallback_rates,
        }
        self.max_primary_retries = max_primary_retries
        self.backoff_seconds = backoff_seconds

        self.total_usage = UsageStats()
        self.usage_by_feature: Dict[str, UsageStats] = {}
        self.usage_by_provider: Dict[str, UsageStats] = {
            primary.name: UsageStats(),
            fallback.name: UsageStats(),
        }
        self.call_history: list[Dict[str, Any]] = []

    def _get_feature_stats(self, feature: str) -> UsageStats:
        if feature not in self.usage_by_feature:
            self.usage_by_feature[feature] = UsageStats()
        return self.usage_by_feature[feature]

    def _record_success(
        self,
        response: LLMResponse,
        feature: str,
        fallback_used: bool,
        transient_errors: int,
    ) -> float:
        in_rate, out_rate = self.rates.get(response.provider, (0.0, 0.0))
        cost = calculate_cost_usd(
            response.input_tokens, response.output_tokens, in_rate, out_rate
        )

        for bucket in (
            self.total_usage,
            self._get_feature_stats(feature),
            self.usage_by_provider.setdefault(response.provider, UsageStats()),
        ):
            bucket.calls += 1
            bucket.transient_errors += transient_errors
            if fallback_used:
                bucket.fallback_calls += 1
            bucket.input_tokens += response.input_tokens
            bucket.output_tokens += response.output_tokens
            bucket.cost_usd += cost

        self.call_history.append(
            {
                "feature": feature,
                "provider": response.provider,
                "fallback_used": fallback_used,
                "failed_safe": False,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": cost,
            }
        )
        return cost

    def _record_fail_safe(self, feature: str, transient_errors: int) -> None:
        for bucket in (self.total_usage, self._get_feature_stats(feature)):
            bucket.calls += 1
            bucket.transient_errors += transient_errors
            bucket.fallback_calls += 1
            bucket.fail_safe_calls += 1

        self.call_history.append(
            {
                "feature": feature,
                "provider": "fail-safe",
                "fallback_used": True,
                "failed_safe": True,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            }
        )

    def complete(
        self, prompt: str, case_note: str, feature: str = "triage"
    ) -> ClientCallResult:
        """Try primary up to (1 + max_primary_retries) times, then fallback, then fail safe."""
        total_primary_attempts = 1 + self.max_primary_retries
        last_error: str | None = None
        transient_errors = 0

        for attempt in range(total_primary_attempts):
            try:
                response = self.primary.complete(prompt, case_note)
                cost = self._record_success(
                    response=response,
                    feature=feature,
                    fallback_used=False,
                    transient_errors=transient_errors,
                )
                return ClientCallResult(
                    response=response,
                    provider_used=response.provider,
                    feature=feature,
                    primary_attempts=attempt + 1,
                    fallback_used=False,
                    failed_safe=False,
                    cost_usd=cost,
                )
            except LLMError as exc:
                transient_errors += 1
                last_error = str(exc)
                if attempt < self.max_primary_retries:
                    delay = (
                        self.backoff_seconds[attempt]
                        if attempt < len(self.backoff_seconds)
                        else self.backoff_seconds[-1]
                    )
                    time.sleep(delay)

        # Primary exhausted -> try fallback once.
        try:
            response = self.fallback.complete(prompt, case_note)
            cost = self._record_success(
                response=response,
                feature=feature,
                fallback_used=True,
                transient_errors=transient_errors,
            )
            return ClientCallResult(
                response=response,
                provider_used=response.provider,
                feature=feature,
                primary_attempts=total_primary_attempts,
                fallback_used=True,
                failed_safe=False,
                cost_usd=cost,
            )
        except LLMError as exc:
            transient_errors += 1
            last_error = f"{last_error} | {exc}"
            self._record_fail_safe(feature=feature, transient_errors=transient_errors)
            return ClientCallResult(
                response=None,
                provider_used="fail-safe",
                feature=feature,
                primary_attempts=total_primary_attempts,
                fallback_used=True,
                failed_safe=True,
                cost_usd=0.0,
                error=last_error,
            )


def build_default_client(
    primary_cfg: ProviderConfig = PRIMARY_PROVIDER_CONFIG,
    fallback_cfg: ProviderConfig = FALLBACK_PROVIDER_CONFIG,
    primary_seed: int | None = None,
    fallback_seed: int | None = None,
) -> ResilientLLMClient:
    """Create a ResilientLLMClient configured with Part 4 provider settings."""
    primary = FakeLLMProvider(
        name=primary_cfg.name,
        failure_rate=primary_cfg.failure_rate,
        malformed_rate=primary_cfg.malformed_rate,
        seed=primary_cfg.seed if primary_seed is None else primary_seed,
    )
    fallback = FakeLLMProvider(
        name=fallback_cfg.name,
        failure_rate=fallback_cfg.failure_rate,
        malformed_rate=fallback_cfg.malformed_rate,
        seed=fallback_cfg.seed if fallback_seed is None else fallback_seed,
    )
    return ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        primary_rates=(primary_cfg.input_cost_per_1m, primary_cfg.output_cost_per_1m),
        fallback_rates=(
            fallback_cfg.input_cost_per_1m,
            fallback_cfg.output_cost_per_1m,
        ),
    )
