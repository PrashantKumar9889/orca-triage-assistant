"""Part 2: Case Triage Assistant orchestrating LLM calls, retries, guardrails, and logging."""

from dataclasses import dataclass
from typing import Any, Dict, List

from audit_logger import AuditLogger
from config import MAX_VALIDATION_RETRIES
from guardrails import (
    SchemaValidationError,
    apply_guardrails,
    build_fail_safe_record,
    validate_schema,
)
from llm_client import ResilientLLMClient
from prompts import build_corrective_prompt, get_prompt


@dataclass
class TriageResult:
    """Full result returned by TriageAssistant.triage(...)."""

    record: Dict[str, Any]
    provider_used: str
    fallback_used: bool
    retry_happened: bool
    transient_retries: int
    validation_retries: int
    guardrail_intervened: bool
    guardrail_reasons: List[str]
    failed_safe: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float


class TriageAssistant:
    """Runs intake notes through the LLM client, schema validator, guardrails, and audit log."""

    def __init__(
        self,
        client: ResilientLLMClient,
        audit_logger: AuditLogger | None = None,
        max_validation_retries: int = MAX_VALIDATION_RETRIES,
    ) -> None:
        self.client = client
        self.audit_logger = audit_logger or AuditLogger()
        self.max_validation_retries = max_validation_retries

    def triage(
        self,
        case_id: str,
        case_note: str,
        prompt_version: str = "v1",
        feature: str = "triage",
    ) -> TriageResult:
        """Triage one case note into a validated, guardrail-enforced structured record."""
        base_prompt = get_prompt(prompt_version)
        current_prompt = base_prompt

        total_input_tokens = 0
        total_output_tokens = 0
        total_cost = 0.0
        transient_retries = 0
        validation_retries = 0
        any_fallback_used = False
        raw_outputs: List[str] = []
        provider_used = "fail-safe"
        validated_record: Dict[str, Any] | None = None
        guardrail_intervened = False
        guardrail_reasons: List[str] = []
        failed_safe = False

        total_validation_attempts = 1 + self.max_validation_retries
        for val_attempt in range(total_validation_attempts):
            call_res = self.client.complete(
                current_prompt, case_note, feature=feature
            )
            transient_retries += max(0, call_res.primary_attempts - 1)
            any_fallback_used = any_fallback_used or call_res.fallback_used
            provider_used = call_res.provider_used
            total_cost += call_res.cost_usd

            if call_res.failed_safe or call_res.response is None:
                raw_outputs.append(f"<ERROR: {call_res.error}>")
                break

            raw_text = call_res.response.text
            raw_outputs.append(raw_text)
            total_input_tokens += call_res.response.input_tokens
            total_output_tokens += call_res.response.output_tokens

            try:
                parsed = validate_schema(raw_text, case_id=case_id)
                validated_record, guardrail_intervened, guardrail_reasons = (
                    apply_guardrails(parsed, is_fallback=call_res.fallback_used)
                )
                break
            except SchemaValidationError as exc:
                if val_attempt < self.max_validation_retries:
                    validation_retries += 1
                    current_prompt = build_corrective_prompt(base_prompt, str(exc))
                else:
                    guardrail_reasons.append(f"validation_exhausted:{exc}")

        if validated_record is None:
            validated_record = build_fail_safe_record(case_id)
            provider_used = "fail-safe"
            failed_safe = True
            guardrail_intervened = True
            guardrail_reasons.append("fail_safe_activated")

        retry_happened = (transient_retries > 0) or (validation_retries > 0)
        raw_model_output = " | ".join(raw_outputs)

        self.audit_logger.log(
            case_id=case_id,
            prompt_version=prompt_version,
            feature=feature,
            provider_used=provider_used,
            raw_model_output=raw_model_output,
            validated_output=validated_record,
            retry_happened=retry_happened,
            transient_retries=transient_retries,
            validation_retries=validation_retries,
            guardrail_intervened=guardrail_intervened,
            guardrail_reasons=guardrail_reasons,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cost_usd=total_cost,
        )

        return TriageResult(
            record=validated_record,
            provider_used=provider_used,
            fallback_used=any_fallback_used,
            retry_happened=retry_happened,
            transient_retries=transient_retries,
            validation_retries=validation_retries,
            guardrail_intervened=guardrail_intervened,
            guardrail_reasons=guardrail_reasons,
            failed_safe=failed_safe,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cost_usd=total_cost,
        )
