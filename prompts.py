"""Part 3: Prompt versions v1 and v2 plus corrective re-prompt helper.

Note: FakeLLMProvider (Appendix B) classifies from case_note keywords rather
than prompt text, while input_tokens scales with prompt word count. Comparing
v1 and v2 therefore isolates token usage and cost differences; real LLM prompt
accuracy effects cannot be demonstrated with FakeLLMProvider.
"""

PROMPT_V1 = (
    "You are an ORCA triage assistant for Solace Relief Network. "
    "Read the case note and return valid JSON with keys: "
    "urgency_tier (Low, Medium, High, Critical), recommended_next_steps, "
    "flags, and confidence (0.0 to 1.0)."
)

PROMPT_V2 = (
    "You are an ORCA emergency case-triage assistant for Solace Relief Network. "
    "Classify each incoming intake note into one urgency_tier using these rules: "
    "Critical means immediate life-safety danger, weapons, or self-harm plans; "
    "High means urgent protection or missing-person risk without immediate weapon threats; "
    "Medium means moderate distress or housing concerns needing scheduled follow-up; "
    "Low means routine check-ins, intake info, or documentation updates. "
    "Return ONLY valid JSON with keys: urgency_tier, recommended_next_steps, flags, "
    "confidence (0.0 to 1.0), and requires_human_review. "
    "Never include clinical diagnoses, medication dosages, or prescribing advice in "
    "recommended_next_steps. "
    'Example: {"urgency_tier": "Low", "recommended_next_steps": '
    '["Log routine update"], "flags": [], "confidence": 0.85, '
    '"requires_human_review": false}.'
)

PROMPTS = {
    "v1": PROMPT_V1,
    "v2": PROMPT_V2,
}


def get_prompt(version: str) -> str:
    """Return prompt text for 'v1' or 'v2'."""
    if version not in PROMPTS:
        raise ValueError(f"Unknown prompt version '{version}'. Expected one of {list(PROMPTS)}.")
    return PROMPTS[version]


def build_corrective_prompt(base_prompt: str, validation_error: str) -> str:
    """Append a corrective instruction when the prior model output failed validation."""
    return (
        f"{base_prompt}\n\n"
        f"CORRECTION REQUIRED: Your previous output was invalid ({validation_error}). "
        "Respond ONLY with raw JSON matching the required schema: "
        '{"urgency_tier": "Low|Medium|High|Critical", '
        '"recommended_next_steps": ["..."], '
        '"flags": [...], "confidence": 0.0-1.0}. '
        "Do not include prose or markdown outside the JSON object."
    )
