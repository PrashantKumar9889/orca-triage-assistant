"""Configuration constants for the ORCA AI Triage Layer.

All provider rates, reliability parameters, retry limits, and guardrail
vocabularies live here so they are easy to inspect and update.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderConfig:
    """Settings and token pricing for one LLM provider."""

    name: str
    failure_rate: float
    malformed_rate: float
    input_cost_per_1m: float
    output_cost_per_1m: float
    seed: int = 42


# Part 4 provider configurations
PRIMARY_PROVIDER_CONFIG = ProviderConfig(
    name="orca-primary",
    failure_rate=0.15,
    malformed_rate=0.05,
    input_cost_per_1m=3.00,
    output_cost_per_1m=15.00,
    seed=42,
)

FALLBACK_PROVIDER_CONFIG = ProviderConfig(
    name="orca-fallback",
    failure_rate=0.02,
    malformed_rate=0.25,
    input_cost_per_1m=0.50,
    output_cost_per_1m=1.50,
    seed=42,
)

# Part 1 & 2 retry settings (agreed design)
MAX_PRIMARY_RETRIES = 2  # 3 total primary attempts before falling back
RETRY_BACKOFF_SECONDS = (0.05, 0.10)  # backoff after attempt 1 and attempt 2
MAX_VALIDATION_RETRIES = 1  # 1 corrective re-prompt on invalid JSON/schema

# Part 2 allowed schema values
ALLOWED_TIERS = ("Low", "Medium", "High", "Critical")
TIER_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}

ALLOWED_FLAGS = frozenset(
    {
        "needs_review",
        "clinical_language_detected",
        "fallback_provider",
        "triage_failed",
    }
)

# Appendix B illustrative list of disallowed clinical/diagnostic terms
DISALLOWED_CLINICAL_TERMS = (
    "diagnose",
    "diagnosis",
    "prescribe",
    "psychiatric disorder",
    "medication dosage",
)

# Fail-safe next steps returned when all retries and fallback fail
FAIL_SAFE_NEXT_STEPS = [
    "Automated triage unavailable; assign immediately to a caseworker for manual review.",
    "Review the raw intake note directly before taking field action.",
]

DEFAULT_AUDIT_LOG_PATH = "logs/triage_audit.jsonl"
