# ORCA AI Layer — Case Triage Assistant, Guardrails & Eval Harness

A lightweight, zero-dependency Python 3.13 implementation of the **ORCA AI Layer** for Solace Relief Network (SRN). It wraps a deterministic `FakeLLMProvider` (Appendix B) with retry/fallback logic, token/cost tracking, structured schema validation, safety guardrails, JSONL audit logging, and an offline evaluation harness.

---

## Project Structure

Each concern lives in its own small, single-purpose file:

| File | Purpose |
|------|---------|
| `config.py` | Part 4 provider rates/failure settings, retry limits, allowed tiers/flags, disallowed clinical terms |
| `fake_provider.py` | Appendix B `FakeLLMProvider`, `LLMError`, and `LLMResponse` (exact unmodified contract) |
| `llm_client.py` | Part 1 `ResilientLLMClient`: primary retries + backoff, fallback, per-feature & per-provider token/cost tracking, fail-safe path |
| `prompts.py` | Prompt `v1` (short baseline) vs `v2` (detailed triage rubric + few-shot), plus corrective re-prompt builder |
| `guardrails.py` | Part 2 JSON schema validation, non-negotiable `Critical` override, fallback review flag, disallowed-language check, fail-safe record |
| `audit_logger.py` | Part 2 JSONL audit trail logger (`logs/triage_audit.jsonl`) |
| `triage_assistant.py` | Part 2 `TriageAssistant`: ties together LLM calls, corrective re-prompting, guardrails, and audit logging |
| `eval_harness.py` | Parts 3 & 4 single-command offline evaluation over Appendix A's 10 cases (`v1` vs `v2`) + 500-case fallback stress check |
| `main.py` | Simple CLI demo running 3 sample cases |
| `tests/test_triage.py` | Standard-library `unittest` suite covering guardrails, retries, fallback, fail-safe, cost math, and audit logs |
| `DESIGN_DECISIONS.md` | Part 5 written brief covering the 5 required design trade-offs |

---

## Provider Configuration (Part 4)

Configured in `config.py`:

| Provider | `failure_rate` | `malformed_rate` | Input ($ / 1M tok) | Output ($ / 1M tok) | Seed |
|----------|----------------|------------------|--------------------|---------------------|------|
| `orca-primary` | `0.15` | `0.05` | `$3.00` | `$15.00` | `42` |
| `orca-fallback` | `0.02` | `0.25` | `$0.50` | `$1.50` | `42` |

### Retry, Fallback, and Guardrail Policy
- **Primary transient retries:** Up to **2 retries** (3 total attempts) on `LLMError`, with `0.05s` and `0.10s` backoff before falling back to `orca-fallback`.
- **Schema validation retry:** Up to **1 corrective re-prompt** when raw output is malformed JSON or violates the schema.
- **Non-negotiable Critical override:** `urgency_tier == "Critical"` always sets `requires_human_review = True` in code.
- **Disallowed clinical language:** If `recommended_next_steps` contains any term from Appendix B's disallowed list (`diagnose`, `diagnosis`, `prescribe`, `psychiatric disorder`, `medication dosage`), the text passes through unchanged with `requires_human_review = True` and `"clinical_language_detected"` in `flags`.
- **Fallback trust policy:** Any response served by `orca-fallback` sets `requires_human_review = True` and adds `"fallback_provider"` to `flags`.
- **Fail-safe output:** When retries and fallback are exhausted, the assistant returns `urgency_tier = "High"`, `requires_human_review = True`, `confidence = 0.0`, `flags = ["triage_failed", "needs_review"]`, and manual-review instructions.

---

## How to Run

No external packages are required (uses Python 3.13 standard library only).

1. **Run the offline eval harness (Parts 3 & 4):**
   ```bash
   python eval_harness.py
   ```
   Runs all 10 Appendix A cases on `v1` and `v2`, prints per-case breakdowns, compares `v1` vs `v2` token/cost and safety metrics, and runs a 500-case stress check to exercise `orca-fallback`.

2. **Run the unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

3. **Run the interactive demo:**
   ```bash
   python main.py
   ```
   Audit logs are written to `logs/triage_audit.jsonl` (and `logs/eval_audit_v1.jsonl` / `logs/eval_audit_v2.jsonl` during evaluation).

---

## Observed Eval Snapshot (`seed=42`)

- **Appendix A (10 cases, `v1` vs `v2`):**
  - Tier agreement: `5/10 (50%)` for both `v1` and `v2`
  - Critical false-negative rate: `0/2 (0%)` (CASE-03 and CASE-06 both classified `Critical`)
  - Under-triage: `2` (`CASE-02`, `CASE-08`) | Over-triage: `3` (`CASE-04`, `CASE-05`, `CASE-10`)
  - Cost (`v1` -> `v2`): `$0.004380` (`$0.000438`/case, 460 input tokens) -> `$0.006828` (`$0.000683`/case, 1,276 input tokens)
  - *Note:* `FakeLLMProvider` classifies using keywords in `case_note` rather than `prompt`, so `v1` vs `v2` isolates token usage and cost differences; prompt-driven accuracy changes require a real LLM.
- **Part 4 Stress Check (500 cases, `v1`):**
  - `orca-primary` served `524` calls with `82` transient errors; `orca-fallback` served `2/500` cases (`0.40%`), with `1/500` fail-safe case.
  - Fallback cost was `$0.000062` vs `$0.000492` at primary rates (saving `$0.000430` across those calls; total batch cost `$0.191810`).
