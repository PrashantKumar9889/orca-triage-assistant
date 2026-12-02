"""Part 2: JSONL audit trail logger for every triage call."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from config import DEFAULT_AUDIT_LOG_PATH


class AuditLogger:
    """Appends one structured JSON record per triage invocation."""

    def __init__(
        self, log_path: str = DEFAULT_AUDIT_LOG_PATH, enabled: bool = True
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled

    def log(
        self,
        *,
        case_id: str,
        prompt_version: str,
        feature: str,
        provider_used: str,
        raw_model_output: str,
        validated_output: Dict[str, Any],
        retry_happened: bool,
        transient_retries: int,
        validation_retries: int,
        guardrail_intervened: bool,
        guardrail_reasons: List[str],
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> Dict[str, Any]:
        """Write an audit entry to disk (if enabled) and return the entry dict."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "prompt_version": prompt_version,
            "feature": feature,
            "provider_used": provider_used,
            "raw_model_output": raw_model_output,
            "validated_output": validated_output,
            "retry_happened": retry_happened,
            "transient_retries": transient_retries,
            "validation_retries": validation_retries,
            "guardrail_intervened": guardrail_intervened,
            "guardrail_reasons": guardrail_reasons,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost_usd, 8),
        }
        if self.enabled:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        return entry
