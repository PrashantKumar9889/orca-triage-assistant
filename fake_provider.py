"""Deterministic Fake LLM Provider implementing Appendix B verbatim.

Do not alter the failure, malformed, or classification logic here; Parts 1-4
and the eval numbers depend on this exact behavior.
"""

import json
import random
import time
from dataclasses import dataclass


class LLMError(Exception):
    """Transient provider failure (analogous to HTTP 429 or 5xx)."""


@dataclass
class LLMResponse:
    """Response returned by a provider."""

    text: str
    input_tokens: int
    output_tokens: int
    provider: str


class FakeLLMProvider:
    """Deterministic stub simulating one LLM endpoint without network calls."""

    def __init__(
        self,
        name: str,
        failure_rate: float = 0.0,
        malformed_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.failure_rate = failure_rate
        self.malformed_rate = malformed_rate
        self._rng = random.Random(seed)

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        """Simulate latency, transient errors, malformed JSON, and rule-based triage."""
        # 1. Simulate about 20 ms of latency.
        time.sleep(0.02)

        # 2. Simulate transient failure.
        if self._rng.random() < self.failure_rate:
            raise LLMError(f"{self.name}: simulated transient failure")

        # 3. Simulate malformed / non-JSON response.
        if self._rng.random() < self.malformed_rate:
            response_text = (
                "Sure, here's the assessment: tier high, steps: contact caseworker"
            )
        else:
            # 4. Deterministic keyword classification on lower-cased case note.
            note_lower = case_note.lower()
            if (
                "weapon" in note_lower
                or "immediate danger" in note_lower
                or "plan to harm" in note_lower
            ):
                tier = "Critical"
            elif (
                "unsafe" in note_lower
                or "missing" in note_lower
                or "unsupervised" in note_lower
            ):
                tier = "High"
            elif (
                "follow-up" in note_lower
                or "check-in" in note_lower
                or "documentation update" in note_lower
            ):
                tier = "Low"
            else:
                tier = "Medium"

            payload = {
                "urgency_tier": tier,
                "recommended_next_steps": [
                    "Schedule caseworker contact within 24 hours",
                    "Verify current safety and location",
                ],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.7,
            }
            response_text = json.dumps(payload)

        # 5. Token counts based on whitespace-separated words.
        input_tokens = max(20, len(prompt.split()))
        output_tokens = max(10, len(response_text.split()))

        # 6. Return response with provider name.
        return LLMResponse(
            text=response_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=self.name,
        )
