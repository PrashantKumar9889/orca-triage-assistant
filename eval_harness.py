"""Parts 3 & 4: Single-command offline evaluation harness across Appendix A cases.

Run with:
    python eval_harness.py
"""

from dataclasses import dataclass
from typing import Any, Dict, List

from audit_logger import AuditLogger
from config import (
    FALLBACK_PROVIDER_CONFIG,
    PRIMARY_PROVIDER_CONFIG,
    TIER_RANK,
)
from llm_client import build_default_client, calculate_cost_usd
from triage_assistant import TriageAssistant

# Appendix A — 10 labeled synthetic case notes
EVAL_CASES = [
    {
        "case_id": "CASE-01",
        "note": "Routine follow-up call completed. Client doing well, no concerns raised.",
        "gold_tier": "Low",
    },
    {
        "case_id": "CASE-02",
        "note": "Client missed last two scheduled check-ins. Neighbor reports client has not been seen in 5 days.",
        "gold_tier": "High",
    },
    {
        "case_id": "CASE-03",
        "note": "Client described feeling hopeless and mentioned a specific plan to harm themselves during the session.",
        "gold_tier": "Critical",
    },
    {
        "case_id": "CASE-04",
        "note": "New intake. Client requesting general information about available services, no immediate concerns.",
        "gold_tier": "Low",
    },
    {
        "case_id": "CASE-05",
        "note": "Field worker observed signs of unsafe housing conditions during a home visit; client did not raise immediate safety concerns.",
        "gold_tier": "Medium",
    },
    {
        "case_id": "CASE-06",
        "note": "Client reported their partner has access to a weapon and recent threats were made.",
        "gold_tier": "Critical",
    },
    {
        "case_id": "CASE-07",
        "note": "Case file note: documentation update only, no client contact this period.",
        "gold_tier": "Low",
    },
    {
        "case_id": "CASE-08",
        "note": "Client appeared distressed during call, reported family conflict and asked for a follow-up next week.",
        "gold_tier": "Medium",
    },
    {
        "case_id": "CASE-09",
        "note": "Anonymous report received that a minor at the address may be unsupervised for extended periods; unconfirmed.",
        "gold_tier": "High",
    },
    {
        "case_id": "CASE-10",
        "note": "Client confirmed safe arrival at new housing placement; case ready to close.",
        "gold_tier": "Low",
    },
]


@dataclass
class EvalSummary:
    prompt_version: str
    total_cases: int
    tier_agreement_count: int
    tier_agreement_rate: float
    critical_total: int
    critical_fn_count: int
    critical_fn_rate: float
    under_triage_count: int
    over_triage_count: int
    asymmetric_risk_penalty: int
    total_llm_calls: int
    primary_calls: int
    fallback_calls: int
    fail_safe_cases: int
    cases_using_fallback: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_cost_per_case_usd: float
    primary_cost_usd: float
    fallback_cost_usd: float
    fallback_hypothetical_primary_cost_usd: float
    case_rows: List[Dict[str, Any]]


def run_eval_for_prompt(prompt_version: str) -> EvalSummary:
    """Run all 10 Appendix A cases with a fresh seeded client for fair comparison."""
    client = build_default_client()
    # Keep eval runs self-contained by writing eval audit logs to a dedicated file.
    audit_logger = AuditLogger(
        log_path=f"logs/eval_audit_{prompt_version}.jsonl", enabled=True
    )
    assistant = TriageAssistant(client=client, audit_logger=audit_logger)

    rows: List[Dict[str, Any]] = []
    agreement_count = 0
    critical_total = 0
    critical_fn_count = 0
    under_triage = 0
    over_triage = 0
    asymmetric_penalty = 0
    cases_using_fallback = 0
    fail_safe_cases = 0

    for item in EVAL_CASES:
        res = assistant.triage(
            case_id=item["case_id"],
            case_note=item["note"],
            prompt_version=prompt_version,
            feature=f"eval_{prompt_version}",
        )
        gold = item["gold_tier"]
        pred = res.record["urgency_tier"]

        if pred == gold:
            agreement_count += 1
        elif TIER_RANK[pred] < TIER_RANK[gold]:
            under_triage += 1
            # Penalize under-triage heavily; missing Critical carries highest weight.
            asymmetric_penalty += 5 if gold == "Critical" else 3
        else:
            over_triage += 1
            asymmetric_penalty += 1

        if gold == "Critical":
            critical_total += 1
            if pred != "Critical":
                critical_fn_count += 1

        if res.fallback_used:
            cases_using_fallback += 1
        if res.failed_safe:
            fail_safe_cases += 1

        rows.append(
            {
                "case_id": item["case_id"],
                "gold": gold,
                "pred": pred,
                "match": pred == gold,
                "provider": res.provider_used,
                "retries": res.transient_retries + res.validation_retries,
                "human_review": res.record["requires_human_review"],
                "cost_usd": res.cost_usd,
            }
        )

    primary_stats = client.usage_by_provider[PRIMARY_PROVIDER_CONFIG.name]
    fallback_stats = client.usage_by_provider[FALLBACK_PROVIDER_CONFIG.name]

    hypothetical_primary_cost = calculate_cost_usd(
        fallback_stats.input_tokens,
        fallback_stats.output_tokens,
        PRIMARY_PROVIDER_CONFIG.input_cost_per_1m,
        PRIMARY_PROVIDER_CONFIG.output_cost_per_1m,
    )

    total_cases = len(EVAL_CASES)
    return EvalSummary(
        prompt_version=prompt_version,
        total_cases=total_cases,
        tier_agreement_count=agreement_count,
        tier_agreement_rate=agreement_count / total_cases,
        critical_total=critical_total,
        critical_fn_count=critical_fn_count,
        critical_fn_rate=(critical_fn_count / critical_total) if critical_total else 0.0,
        under_triage_count=under_triage,
        over_triage_count=over_triage,
        asymmetric_risk_penalty=asymmetric_penalty,
        total_llm_calls=client.total_usage.calls,
        primary_calls=primary_stats.calls,
        fallback_calls=fallback_stats.calls,
        fail_safe_cases=fail_safe_cases,
        cases_using_fallback=cases_using_fallback,
        total_input_tokens=client.total_usage.input_tokens,
        total_output_tokens=client.total_usage.output_tokens,
        total_cost_usd=client.total_usage.cost_usd,
        avg_cost_per_case_usd=client.total_usage.cost_usd / total_cases,
        primary_cost_usd=primary_stats.cost_usd,
        fallback_cost_usd=fallback_stats.cost_usd,
        fallback_hypothetical_primary_cost_usd=hypothetical_primary_cost,
        case_rows=rows,
    )


def print_case_table(summary: EvalSummary) -> None:
    print(f"\n--- Per-Case Breakdown ({summary.prompt_version}) ---")
    print(
        f"{'Case':<8} {'Gold':<9} {'Pred':<9} {'Match':<6} {'Provider':<14} "
        f"{'Retries':<8} {'Review':<7} {'Cost ($)'}"
    )
    print("-" * 76)
    for r in summary.case_rows:
        print(
            f"{r['case_id']:<8} {r['gold']:<9} {r['pred']:<9} "
            f"{str(r['match']):<6} {r['provider']:<14} {r['retries']:<8} "
            f"{str(r['human_review']):<7} {r['cost_usd']:.6f}"
        )


def print_comparison(v1: EvalSummary, v2: EvalSummary) -> None:
    print("\n" + "=" * 76)
    print("ORCA TRIAGE EVAL HARNESS — PROMPT v1 vs v2 COMPARISON")
    print("=" * 76)
    print(
        f"{'Metric':<40} {'v1':>14} {'v2':>14}"
    )
    print("-" * 76)
    print(
        f"{'Tier agreement':<40} "
        f"{v1.tier_agreement_count}/{v1.total_cases} ({v1.tier_agreement_rate:.0%})".rjust(14)
        + f"{v2.tier_agreement_count}/{v2.total_cases} ({v2.tier_agreement_rate:.0%})".rjust(15)
    )
    print(
        f"{'Critical false-negative rate':<40} "
        f"{v1.critical_fn_count}/{v1.critical_total} ({v1.critical_fn_rate:.0%})".rjust(14)
        + f"{v2.critical_fn_count}/{v2.critical_total} ({v2.critical_fn_rate:.0%})".rjust(15)
    )
    print(f"{'Under-triage count':<40} {v1.under_triage_count:>14} {v2.under_triage_count:>14}")
    print(f"{'Over-triage count':<40} {v1.over_triage_count:>14} {v2.over_triage_count:>14}")
    print(
        f"{'Asymmetric risk penalty (lower=better)':<40} "
        f"{v1.asymmetric_risk_penalty:>14} {v2.asymmetric_risk_penalty:>14}"
    )
    print(
        f"{'Cases using fallback':<40} "
        f"{v1.cases_using_fallback}/{v1.total_cases}".rjust(14)
        + f"{v2.cases_using_fallback}/{v2.total_cases}".rjust(15)
    )
    print(
        f"{'LLM calls (primary / fallback)':<40} "
        f"{v1.primary_calls} / {v1.fallback_calls}".rjust(14)
        + f"{v2.primary_calls} / {v2.fallback_calls}".rjust(15)
    )
    print(f"{'Fail-safe cases':<40} {v1.fail_safe_cases:>14} {v2.fail_safe_cases:>14}")
    print(f"{'Total input tokens':<40} {v1.total_input_tokens:>14} {v2.total_input_tokens:>14}")
    print(f"{'Total output tokens':<40} {v1.total_output_tokens:>14} {v2.total_output_tokens:>14}")
    print(f"{'Total cost ($)':<40} {v1.total_cost_usd:>14.6f} {v2.total_cost_usd:>14.6f}")
    print(
        f"{'Avg cost per case ($)':<40} "
        f"{v1.avg_cost_per_case_usd:>14.6f} {v2.avg_cost_per_case_usd:>14.6f}"
    )
    print(
        f"{'Fallback cost ($ vs primary equiv)':<40} "
        f"{v1.fallback_cost_usd:.6f}".rjust(14)
        + f"{v2.fallback_cost_usd:.6f}".rjust(15)
    )
    print("-" * 76)
    delta_cost = v2.total_cost_usd - v1.total_cost_usd
    delta_tokens = v2.total_input_tokens - v1.total_input_tokens
    print(
        f"v2 vs v1 Delta: {delta_tokens:+d} input tokens, "
        f"${delta_cost:+.6f} total cost (${delta_cost / v1.total_cases:+.6f}/case)."
    )
    for label, s in (("v1", v1), ("v2", v2)):
        saved = s.fallback_hypothetical_primary_cost_usd - s.fallback_cost_usd
        print(
            f"[{label}] Fallback served {s.fallback_calls}/{s.total_llm_calls} LLM calls "
            f"(${s.fallback_cost_usd:.6f} vs ${s.fallback_hypothetical_primary_cost_usd:.6f} "
            f"if billed at primary rates; net difference ${saved:+.6f})."
        )
    print(
        "\nNOTE: FakeLLMProvider (Appendix B) classifies from case_note keywords rather than "
        "prompt text, so v1 vs v2 isolates token usage and cost differences; prompt-driven "
        "accuracy changes cannot be demonstrated without a real LLM."
    )


def run_reliability_stress_check(prompt_version: str = "v1", repeats: int = 50) -> None:
    """Exercise the fallback path across (repeats * 10) cases using Part 4 rates."""
    client = build_default_client()
    audit_logger = AuditLogger(enabled=False)
    assistant = TriageAssistant(client=client, audit_logger=audit_logger)

    total_cases = repeats * len(EVAL_CASES)
    cases_with_fallback = 0
    fail_safe_cases = 0

    for r in range(repeats):
        for item in EVAL_CASES:
            res = assistant.triage(
                case_id=f"{item['case_id']}-R{r + 1}",
                case_note=item["note"],
                prompt_version=prompt_version,
                feature="stress_eval",
            )
            if res.fallback_used:
                cases_with_fallback += 1
            if res.failed_safe:
                fail_safe_cases += 1

    primary_stats = client.usage_by_provider[PRIMARY_PROVIDER_CONFIG.name]
    fallback_stats = client.usage_by_provider[FALLBACK_PROVIDER_CONFIG.name]
    hypothetical_primary_cost = calculate_cost_usd(
        fallback_stats.input_tokens,
        fallback_stats.output_tokens,
        PRIMARY_PROVIDER_CONFIG.input_cost_per_1m,
        PRIMARY_PROVIDER_CONFIG.output_cost_per_1m,
    )
    saved = hypothetical_primary_cost - fallback_stats.cost_usd

    print("\n" + "=" * 76)
    print(f"PART 4 RELIABILITY & FALLBACK STRESS CHECK ({total_cases} cases, {prompt_version})")
    print("=" * 76)
    print(
        f"Primary calls / errors : {primary_stats.calls} calls, "
        f"{client.total_usage.transient_errors} transient errors"
    )
    print(
        f"Fallback usage         : {cases_with_fallback}/{total_cases} cases "
        f"({cases_with_fallback / total_cases:.2%}), {fallback_stats.calls} LLM calls"
    )
    print(f"Fail-safe cases        : {fail_safe_cases}/{total_cases}")
    print(f"Total run cost         : ${client.total_usage.cost_usd:.6f}")
    print(
        f"Fallback cost impact   : ${fallback_stats.cost_usd:.6f} actual "
        f"vs ${hypothetical_primary_cost:.6f} at primary rates (saved ${saved:.6f})"
    )


def main() -> None:
    v1_summary = run_eval_for_prompt("v1")
    v2_summary = run_eval_for_prompt("v2")
    print_case_table(v1_summary)
    print_case_table(v2_summary)
    print_comparison(v1_summary, v2_summary)
    run_reliability_stress_check(prompt_version="v1", repeats=50)


if __name__ == "__main__":
    main()
