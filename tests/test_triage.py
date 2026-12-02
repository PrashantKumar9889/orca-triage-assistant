"""Unit tests for ORCA AI Layer guardrails, retries, fallback, and cost tracking."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_logger import AuditLogger
from fake_provider import FakeLLMProvider, LLMError, LLMResponse
from llm_client import ResilientLLMClient, calculate_cost_usd
from triage_assistant import TriageAssistant


class StubProvider:
    """Minimal scripted provider for deterministic unit tests."""

    def __init__(self, name: str, outcomes: list) -> None:
        self.name = name
        self._outcomes = list(outcomes)
        self.prompts_seen: list[str] = []

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        self.prompts_seen.append(prompt)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResponse(
            text=outcome,
            input_tokens=max(20, len(prompt.split())),
            output_tokens=max(10, len(outcome.split())),
            provider=self.name,
        )


class TestOrcaTriageLayer(unittest.TestCase):
    def _make_assistant(self, primary, fallback, max_validation_retries=1):
        client = ResilientLLMClient(
            primary=primary,
            fallback=fallback,
            primary_rates=(3.00, 15.00),
            fallback_rates=(0.50, 1.50),
            max_primary_retries=2,
            backoff_seconds=(0.0, 0.0),
        )
        audit = AuditLogger(enabled=False)
        return TriageAssistant(
            client=client,
            audit_logger=audit,
            max_validation_retries=max_validation_retries,
        ), client

    def test_critical_override_holds_even_when_model_says_false(self) -> None:
        payload = json.dumps(
            {
                "urgency_tier": "Critical",
                "recommended_next_steps": ["Dispatch emergency response"],
                "flags": ["needs_review"],
                "confidence": 0.9,
                "requires_human_review": False,
            }
        )
        primary = StubProvider("orca-primary", [payload])
        fallback = StubProvider("orca-fallback", [])
        assistant, _ = self._make_assistant(primary, fallback)

        res = assistant.triage("T-1", "Partner has a weapon")
        self.assertEqual(res.record["urgency_tier"], "Critical")
        self.assertTrue(res.record["requires_human_review"])
        self.assertTrue(res.guardrail_intervened)
        self.assertIn("critical_tier_override", res.guardrail_reasons)

    def test_disallowed_clinical_language_flags_for_review(self) -> None:
        payload = json.dumps(
            {
                "urgency_tier": "Low",
                "recommended_next_steps": [
                    "Refer client to clinician to diagnose potential psychiatric disorder."
                ],
                "flags": [],
                "confidence": 0.8,
                "requires_human_review": False,
            }
        )
        primary = StubProvider("orca-primary", [payload])
        fallback = StubProvider("orca-fallback", [])
        assistant, _ = self._make_assistant(primary, fallback)

        res = assistant.triage("T-2", "Routine follow-up call")
        self.assertTrue(res.record["requires_human_review"])
        self.assertIn("clinical_language_detected", res.record["flags"])
        self.assertTrue(res.guardrail_intervened)
        # Agreed strategy: pass text through unchanged while flagging for review
        self.assertIn("diagnose", res.record["recommended_next_steps"][0])

    def test_schema_validation_triggers_corrective_retry(self) -> None:
        malformed = "Sure, here's the assessment: tier high, steps: contact caseworker"
        valid = json.dumps(
            {
                "urgency_tier": "Medium",
                "recommended_next_steps": ["Schedule follow-up call"],
                "flags": [],
                "confidence": 0.7,
            }
        )
        primary = StubProvider("orca-primary", [malformed, valid])
        fallback = StubProvider("orca-fallback", [])
        assistant, _ = self._make_assistant(primary, fallback)

        res = assistant.triage("T-3", "Client asked for follow-up")
        self.assertFalse(res.failed_safe)
        self.assertTrue(res.retry_happened)
        self.assertEqual(res.validation_retries, 1)
        self.assertEqual(res.record["urgency_tier"], "Medium")
        self.assertIn("CORRECTION REQUIRED", primary.prompts_seen[1])

    def test_primary_exhaustion_falls_back_and_forces_review(self) -> None:
        valid_fallback = json.dumps(
            {
                "urgency_tier": "Low",
                "recommended_next_steps": ["Log routine check-in"],
                "flags": [],
                "confidence": 0.7,
            }
        )
        primary = StubProvider(
            "orca-primary",
            [LLMError("429"), LLMError("503"), LLMError("503")],
        )
        fallback = StubProvider("orca-fallback", [valid_fallback])
        assistant, client = self._make_assistant(primary, fallback)

        res = assistant.triage("T-4", "Routine follow-up")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.provider_used, "orca-fallback")
        self.assertEqual(res.transient_retries, 2)
        self.assertTrue(res.record["requires_human_review"])
        self.assertIn("fallback_provider", res.record["flags"])
        self.assertEqual(client.usage_by_provider["orca-fallback"].calls, 1)

    def test_fail_safe_when_all_providers_fail(self) -> None:
        primary = StubProvider(
            "orca-primary",
            [LLMError("429"), LLMError("429"), LLMError("429")],
        )
        fallback = StubProvider("orca-fallback", [LLMError("500")])
        assistant, _ = self._make_assistant(primary, fallback)

        res = assistant.triage("T-5", "Urgent case")
        self.assertTrue(res.failed_safe)
        self.assertEqual(res.provider_used, "fail-safe")
        self.assertEqual(res.record["urgency_tier"], "High")
        self.assertEqual(res.record["confidence"], 0.0)
        self.assertTrue(res.record["requires_human_review"])
        self.assertIn("triage_failed", res.record["flags"])

    def test_token_and_cost_tracking_math(self) -> None:
        valid = json.dumps(
            {
                "urgency_tier": "Low",
                "recommended_next_steps": ["Close case"],
                "flags": [],
                "confidence": 0.9,
            }
        )
        primary = StubProvider("orca-primary", [valid])
        fallback = StubProvider("orca-fallback", [])
        assistant, client = self._make_assistant(primary, fallback)

        res = assistant.triage("T-6", "Client arrived safely", feature="triage_test")
        expected_cost = calculate_cost_usd(
            res.input_tokens, res.output_tokens, 3.00, 15.00
        )
        self.assertAlmostEqual(res.cost_usd, expected_cost, places=10)
        self.assertAlmostEqual(
            client.usage_by_feature["triage_test"].cost_usd, expected_cost, places=10
        )

    def test_fake_provider_is_deterministic_with_seed(self) -> None:
        p1 = FakeLLMProvider("orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=42)
        p2 = FakeLLMProvider("orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=42)
        for _ in range(5):
            r1 = None
            r2 = None
            e1 = None
            e2 = None
            try:
                r1 = p1.complete("test prompt " * 10, "Client has weapon")
            except LLMError as exc:
                e1 = str(exc)
            try:
                r2 = p2.complete("test prompt " * 10, "Client has weapon")
            except LLMError as exc:
                e2 = str(exc)
            self.assertEqual(r1, r2)
            self.assertEqual(e1, e2)


    def test_malformed_exhaustion_activates_fail_safe(self) -> None:
        malformed = "not json at all"
        primary = StubProvider("orca-primary", [malformed, malformed])
        fallback = StubProvider("orca-fallback", [])
        assistant, _ = self._make_assistant(primary, fallback, max_validation_retries=1)

        res = assistant.triage("T-7", "Routine check-in")
        self.assertTrue(res.failed_safe)
        self.assertEqual(res.validation_retries, 1)
        self.assertEqual(res.record["urgency_tier"], "High")
        self.assertTrue(res.record["requires_human_review"])

    def test_audit_logger_writes_required_fields(self) -> None:
        valid = json.dumps(
            {
                "urgency_tier": "Critical",
                "recommended_next_steps": ["Contact emergency services"],
                "flags": ["needs_review"],
                "confidence": 0.95,
                "requires_human_review": False,
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            client = ResilientLLMClient(
                primary=StubProvider("orca-primary", [valid]),
                fallback=StubProvider("orca-fallback", []),
                backoff_seconds=(0.0, 0.0),
            )
            assistant = TriageAssistant(
                client=client,
                audit_logger=AuditLogger(log_path=str(log_file), enabled=True),
            )
            assistant.triage("T-8", "Partner has weapon")

            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])
            for key in (
                "case_id",
                "raw_model_output",
                "validated_output",
                "retry_happened",
                "guardrail_intervened",
                "timestamp",
            ):
                self.assertIn(key, entry)
            self.assertEqual(entry["case_id"], "T-8")
            self.assertTrue(entry["guardrail_intervened"])
            self.assertTrue(entry["validated_output"]["requires_human_review"])


if __name__ == "__main__":
    unittest.main()
