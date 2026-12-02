"""Part 2: Schema validation, Critical-tier override, and disallowed-language guardrails."""

import json
import re
from typing import Any, Dict, List, Tuple

from config import (
    ALLOWED_FLAGS,
    ALLOWED_TIERS,
    DISALLOWED_CLINICAL_TERMS,
    FAIL_SAFE_NEXT_STEPS,
)


class SchemaValidationError(Exception):
    """Raised when raw LLM output does not match the required triage JSON schema."""


def validate_schema(raw_text: str, case_id: str) -> Dict[str, Any]:
    """Parse raw model text and validate against the ORCA triage schema."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Malformed JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise SchemaValidationError("Model output must be a JSON object.")

    tier = parsed.get("urgency_tier")
    if tier not in ALLOWED_TIERS:
        raise SchemaValidationError(
            f"Invalid urgency_tier '{tier}'. Must be one of {ALLOWED_TIERS}."
        )

    steps = parsed.get("recommended_next_steps")
    if (
        not isinstance(steps, list)
        or len(steps) == 0
        or not all(isinstance(s, str) and s.strip() for s in steps)
    ):
        raise SchemaValidationError(
            "recommended_next_steps must be a non-empty list of non-empty strings."
        )

    flags = parsed.get("flags")
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        raise SchemaValidationError("flags must be a list of strings.")
    invalid_flags = [f for f in flags if f not in ALLOWED_FLAGS]
    if invalid_flags:
        raise SchemaValidationError(
            f"Invalid flags {invalid_flags}. Allowed: {sorted(ALLOWED_FLAGS)}."
        )

    confidence = parsed.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        raise SchemaValidationError("confidence must be a number between 0.0 and 1.0.")

    # FakeLLMProvider omits requires_human_review; default to False before guardrails run.
    requires_human_review = parsed.get("requires_human_review", False)
    if not isinstance(requires_human_review, bool):
        raise SchemaValidationError("requires_human_review must be a boolean.")

    return {
        "case_id": case_id,
        "urgency_tier": tier,
        "recommended_next_steps": [s.strip() for s in steps],
        "flags": list(dict.fromkeys(flags)),  # preserve order, deduplicate
        "confidence": float(confidence),
        "requires_human_review": requires_human_review,
    }


def find_disallowed_terms(steps: List[str]) -> List[str]:
    """Return any disallowed clinical/diagnostic terms found in recommended_next_steps."""
    joined = " ".join(steps).lower()
    matched: List[str] = []
    for term in DISALLOWED_CLINICAL_TERMS:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pattern, joined):
            matched.append(term)
    return matched


def apply_guardrails(
    record: Dict[str, Any], is_fallback: bool = False
) -> Tuple[Dict[str, Any], bool, List[str]]:
    """Enforce Critical-tier override, fallback review policy, and clinical-language check.

    Disallowed-language strategy (agreed design):
    Pass the steps through unchanged, force requires_human_review=True, and attach
    the 'clinical_language_detected' flag so a human caseworker reviews before acting.
    """
    guarded = dict(record)
    guarded["flags"] = list(record["flags"])
    reasons: List[str] = []

    # 1. Non-negotiable Critical override (code-enforced regardless of model output).
    if guarded["urgency_tier"] == "Critical":
        if not guarded["requires_human_review"]:
            reasons.append("critical_tier_override")
        guarded["requires_human_review"] = True

    # 2. Fallback provider trust rule (higher malformed_rate -> require human review).
    if is_fallback:
        guarded["requires_human_review"] = True
        if "fallback_provider" not in guarded["flags"]:
            guarded["flags"].append("fallback_provider")
        reasons.append("fallback_provider_review")

    # 3. Disallowed clinical/diagnostic language guardrail.
    matched_terms = find_disallowed_terms(guarded["recommended_next_steps"])
    if matched_terms:
        guarded["requires_human_review"] = True
        if "clinical_language_detected" not in guarded["flags"]:
            guarded["flags"].append("clinical_language_detected")
        reasons.append(f"disallowed_clinical_language:{','.join(matched_terms)}")

    return guarded, len(reasons) > 0, reasons


def build_fail_safe_record(case_id: str) -> Dict[str, Any]:
    """Documented fail-safe output when retries and fallback are exhausted."""
    return {
        "case_id": case_id,
        "urgency_tier": "High",
        "recommended_next_steps": list(FAIL_SAFE_NEXT_STEPS),
        "flags": ["triage_failed", "needs_review"],
        "confidence": 0.0,
        "requires_human_review": True,
    }
