"""Simple CLI demo showing the ORCA Triage Assistant on sample cases.

Run with:
    python main.py
"""

import json

from llm_client import build_default_client
from triage_assistant import TriageAssistant


def main() -> None:
    client = build_default_client()
    assistant = TriageAssistant(client=client)

    samples = [
        (
            "DEMO-01",
            "Routine follow-up call completed. Client doing well, no concerns raised.",
        ),
        (
            "DEMO-02",
            "Client reported their partner has access to a weapon and recent threats were made.",
        ),
        (
            "DEMO-03",
            "Field worker observed signs of unsafe housing conditions during a home visit.",
        ),
    ]

    for case_id, note in samples:
        result = assistant.triage(case_id=case_id, case_note=note, prompt_version="v2")
        print(f"\n=== {case_id} (provider: {result.provider_used}, cost: ${result.cost_usd:.6f}) ===")
        print(json.dumps(result.record, indent=2))
        if result.guardrail_intervened:
            print(f"Guardrails triggered: {result.guardrail_reasons}")

    print("\nCumulative feature usage (triage):")
    stats = client.usage_by_feature["triage"]
    print(
        f"  calls={stats.calls}, input_tokens={stats.input_tokens}, "
        f"output_tokens={stats.output_tokens}, cost=${stats.cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
