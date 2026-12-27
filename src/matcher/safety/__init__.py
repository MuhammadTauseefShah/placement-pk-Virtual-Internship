"""Fairness audits and safety guardrails — Week 4."""

from src.matcher.safety.fairness import evaluate_fairness
from src.matcher.safety.guardrails import (
    REDACTED_CNIC,
    REDACTED_EMAIL,
    REDACTED_PHONE,
    GroundedFeedback,
    PromptInjectionReport,
    SafeInput,
    build_offline_feedback,
    detect_prompt_injection,
    enforce_grounded_contract,
    generate_career_feedback,
    prepare_safe_input,
    redact_pii,
)

__all__ = [
    "evaluate_fairness",
    "GroundedFeedback",
    "PromptInjectionReport",
    "REDACTED_CNIC",
    "REDACTED_EMAIL",
    "REDACTED_PHONE",
    "SafeInput",
    "build_offline_feedback",
    "detect_prompt_injection",
    "enforce_grounded_contract",
    "generate_career_feedback",
    "prepare_safe_input",
    "redact_pii",
]
