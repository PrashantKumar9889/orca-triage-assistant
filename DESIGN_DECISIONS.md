# ORCA AI Layer — Design Decisions Brief (Part 5)

This brief explains the engineering trade-offs implemented in the ORCA triage layer, grounded in the Part 4 provider configuration (`orca-primary`: `failure_rate=0.15`, `malformed_rate=0.05`, `$3/$15` per 1M tokens; `orca-fallback`: `failure_rate=0.02`, `malformed_rate=0.25`, `$0.50/$1.50` per 1M tokens) and our evaluation runs.

---

### 1. Guardrail Enforcement Strategy (Disallowed Clinical Language)

For `recommended_next_steps` containing disallowed clinical or diagnostic terms (such as `"diagnose"`, `"prescribe"`, or `"medication dosage"`), I chose **pass through + flag for mandatory human review** (`apply_guardrails` in `guardrails.py`): the text is preserved as-is, `requires_human_review` is forced to `True`, `"clinical_language_detected"` is added to `flags`, and the matched term is recorded in the audit log.

I chose this over **stripping** because deleting words or sentences from an LLM's output can silently break context or remove the urgent part of an instruction (e.g., turning *"Contact medical staff to assess medication dosage issue"* into a vague fragment). I chose it over **reject-and-retry** because a corrective retry adds extra token cost and latency, and if the second response still triggers the list, we still have to fall back to human review anyway.

**Would my answer differ between a `Critical` case and a `Low` case?**
Yes. On a **`Critical`** case, `requires_human_review` is already forced `True` by the non-negotiable Critical override, so passing the original note through with a `"clinical_language_detected"` warning is the right choice—we do not want to delay an urgent escalation with another LLM round-trip, and a human supervisor will read the output before acting anyway. On a **`Low`** case, however, a caseworker might rely more heavily on automated routing without deep review; in a higher-volume production system, rejecting and re-prompting once on `Low` cases (or hiding the offending step until reviewed) could keep routine queues cleaner without risking life-safety delay.

---

### 2. Fallback Provider Trust

Results served by `orca-fallback` should **not** be treated identically downstream to results served by `orca-primary`. In our code (`guardrails.py`), whenever `is_fallback=True`, we force `requires_human_review = True`, add `"fallback_provider"` to `flags`, and record `provider_used = "orca-fallback"` in `logs/triage_audit.jsonl`.

The Part 4 numbers explain why: `orca-fallback` fails outright far less often (`0.02` vs `0.15`), but its `malformed_rate` is **5x higher** (`0.25` vs `0.05`). Even when a fallback response happens to pass JSON schema validation, a weaker/cheaper model (`$0.50/$1.50` vs `$3.00/$15.00`) that fails formatting instructions 25% of the time is also more likely to miss subtle risk cues inside ambiguous intake notes (like `CASE-02` or `CASE-08` in Appendix A). In our 500-case stress run, fallback only triggered on **2 out of 500 cases (0.40%)**, so forcing human review on fallback responses adds almost zero workload to caseworkers while protecting field decisions against lower-trust model outputs.

---

### 3. Eval Metric Choice Under Asymmetric Risk

Plain tier accuracy treats all mistakes equally—for example, in our 10-case Appendix A eval, overall agreement is `5/10 (50%)`, which mixes `3` over-triage errors (`CASE-04`, `CASE-05`, `CASE-10`) with `2` under-triage errors (`CASE-02`: `High -> Low`, `CASE-08`: `Medium -> Low`) and gives no signal about whether a life-safety case was missed.

To capture asymmetric risk in `eval_harness.py`, I computed three metrics alongside overall agreement:
1. **Critical False-Negative Rate (`critical_fn_rate`):** fraction of `Critical` gold cases predicted lower than `Critical` (`0/2 = 0%` in our eval on `CASE-03` and `CASE-06`). This directly tracks the single most dangerous failure mode.
2. **Directional Error Counts (`under_triage_count` vs `over_triage_count`):** separates dangerous down-scoring (`2` cases) from conservative up-scoring (`3` cases).
3. **Weighted Asymmetric Risk Penalty:** `5` points for missing a `Critical` case, `3` points for non-Critical under-triage, and `1` point for over-triage (`9` points total in our eval). This gives a single regression number that reflects real operational harm rather than treating `Low -> Medium` as equal to `Critical -> Low`.

---

### 4. Regression Gate (`+4%` Overall Agreement vs `2x` Critical False-Negative Rate)

I would make a **No-Go** call: block `v2` from deploying and keep `v1` in production.

In a humanitarian emergency triage workflow, doubling the `Critical` false-negative rate is an unacceptable safety regression—even if `v2` gains `+4%` overall accuracy on `Low` and `Medium` cases. When a `Medium` or `Low` case is misclassified, a caseworker loses time or follows up slightly out of order; when a `Critical` case (self-harm plan or weapon threat) is under-triaged, a person in immediate danger may not receive intervention in time, and our `Critical` `requires_human_review` override never fires because the tier was never predicted as `Critical`. Rather than shipping `v2`, I would inspect the specific `Critical` cases that `v2` missed, refine the prompt or rule-based pre-checks for high-risk signals, and only promote `v2` once overall accuracy improves *without* regressing `Critical` recall.

---

### 5. Cost vs. Safety Trade-Off (Retry Limit and Fail-Safe Output)

In `config.py`, `llm_client.py`, and `triage_assistant.py`, I set concrete stopping rules:
- **Transient error limit:** at most **2 retries on `orca-primary`** (3 total primary attempts with `0.05s` and `0.10s` backoff), followed by **1 attempt on `orca-fallback`**. With `failure_rate = 0.15`, 3 primary attempts already achieve $1 - 0.15^3 = 99.66\%$ primary completion before touching fallback (observed in our 500-case stress run: `524` primary calls, `82` transient errors, only `2` fallback calls). Retrying primary a 4th time adds latency for almost no gain (`0.15^4 = 0.05%`).
- **Schema validation limit:** at most **1 corrective re-prompt** (`MAX_VALIDATION_RETRIES = 1`). On `orca-primary` (`malformed_rate = 0.05`), two consecutive malformed outputs happen only $0.05^2 = 0.25\%$ of the time; even on `orca-fallback` (`malformed_rate = 0.25`), spending a 2nd or 3rd corrective re-prompt burns extra input/output tokens and latency on a model that is already struggling to follow instructions.

When either transient attempts or the single corrective validation retry are exhausted, the pipeline stops and returns a **fail-safe record** (`build_fail_safe_record` in `guardrails.py`):
- `urgency_tier`: `"High"` (elevated enough to get timely attention without falsely flooding the `Critical` emergency queue on every network outage)
- `requires_human_review`: `true`
- `confidence`: `0.0`
- `flags`: `["triage_failed", "needs_review"]`
- `recommended_next_steps`: explicit instruction for immediate manual caseworker review of the raw intake note.
